-- Copyright 2026 Google LLC
--
-- Licensed under the Apache License, Version 2.0 (the "License");
-- you may not use this file except in compliance with the License.
-- You may obtain a copy of the License at
--
--      http://www.apache.org/licenses/LICENSE-2.0
--
-- Unless required by applicable law or agreed to in writing, software
-- distributed under the License is distributed on an "AS IS" BASIS,
-- WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
-- See the License for the specific language governing permissions and
-- limitations under the License.

{-# OPTIONS_HADDOCK hide #-}
{-|
Plumbing for calling Haskell code from MLIR C API callbacks.

Every callback registered with MLIR receives a 'StablePtr' to a Haskell
closure as its @userData@. A small set of statically defined C trampolines
(declared in 'callbackDecls') adapts each C callback signature to one of the
few closure shapes below and calls into Haskell through a @foreign export@.
Whenever MLIR owns the callback (patterns, passes, diagnostic handlers), the
'StablePtr' is released by MLIR through @HaskellMlirFreeUserData@.

Haskell exceptions must never unwind through C++ frames, so closures are
wrapped with 'guarded', which records the first exception in an t'ErrorSlot'
and returns a fallback value to MLIR. The driver that triggered the callback
then rethrows it with 'rethrowPending'.
-}
module MLIR.Native.Callback where

import Foreign.Ptr
import Foreign.StablePtr
import qualified Language.C.Inline as C

import Control.Exception
import Control.Monad ((>=>))
import Data.IORef
import Data.Maybe (catMaybes)
import Text.RawString.QQ

import MLIR.Native.FFI

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Diagnostics.h"
C.include "mlir-c/Pass.h"
C.include "mlir-c/Rewrite.h"

--------------------------------------------------------------------------------
-- Closure shapes

-- | A callback taking a single pointer argument.
type Callback1 = Ptr () -> IO C.CInt
-- | A callback taking two pointer arguments.
type Callback2 = Ptr () -> Ptr () -> IO C.CInt
-- | A conversion pattern callback: operation, operand count, operands, rewriter.
type CallbackConversion = Ptr () -> C.CIntPtr -> Ptr () -> Ptr () -> IO C.CInt
-- | A materialization callback: rewriter, output type, input count, inputs,
-- location and (possibly null) original type. Returns a value or null.
type CallbackMaterialization =
  Ptr () -> Ptr () -> C.CIntPtr -> Ptr () -> Ptr () -> Ptr () -> IO (Ptr ())

callback1 :: StablePtr Callback1 -> Ptr () -> IO C.CInt
callback1 sp a = deRefStablePtr sp >>= \f -> f a

callback2 :: StablePtr Callback2 -> Ptr () -> Ptr () -> IO C.CInt
callback2 sp a b = deRefStablePtr sp >>= \f -> f a b

callbackConversion :: StablePtr CallbackConversion
                   -> Ptr () -> C.CIntPtr -> Ptr () -> Ptr () -> IO C.CInt
callbackConversion sp op n operands rewriter =
  deRefStablePtr sp >>= \f -> f op n operands rewriter

callbackMaterialization :: StablePtr CallbackMaterialization
                        -> Ptr () -> Ptr () -> C.CIntPtr -> Ptr () -> Ptr () -> Ptr ()
                        -> IO (Ptr ())
callbackMaterialization sp rewriter ty n inputs loc origTy =
  deRefStablePtr sp >>= \f -> f rewriter ty n inputs loc origTy

cloneStablePtr :: StablePtr a -> IO (StablePtr a)
cloneStablePtr sp = deRefStablePtr sp >>= newStablePtr

foreign export ccall "hsMlirCallback1"
  callback1 :: StablePtr Callback1 -> Ptr () -> IO C.CInt
foreign export ccall "hsMlirCallback2"
  callback2 :: StablePtr Callback2 -> Ptr () -> Ptr () -> IO C.CInt
foreign export ccall "hsMlirCallbackConversion"
  callbackConversion :: StablePtr CallbackConversion
                     -> Ptr () -> C.CIntPtr -> Ptr () -> Ptr () -> IO C.CInt
foreign export ccall "hsMlirCallbackMaterialization"
  callbackMaterialization :: StablePtr CallbackMaterialization
                          -> Ptr () -> Ptr () -> C.CIntPtr -> Ptr () -> Ptr () -> Ptr ()
                          -> IO (Ptr ())
foreign export ccall "hsMlirCloneStablePtr"
  cloneStablePtr :: StablePtr () -> IO (StablePtr ())

--------------------------------------------------------------------------------
-- C trampolines

C.verbatim [r|
extern int hsMlirCallback1(void* sp, void* a);
extern int hsMlirCallback2(void* sp, void* a, void* b);
extern int hsMlirCallbackConversion(void* sp, void* op, intptr_t n,
                                    void* operands, void* rewriter);
extern void* hsMlirCallbackMaterialization(void* sp, void* rewriter, void* type,
                                           intptr_t n, void* inputs, void* loc,
                                           void* origType);
extern void* hsMlirCloneStablePtr(void* sp);
extern void hs_free_stable_ptr(void* sp);

void HaskellMlirFreeUserData(void* userData) {
  hs_free_stable_ptr(userData);
}

void* HaskellMlirCloneUserData(void* userData) {
  return hsMlirCloneStablePtr(userData);
}

MlirWalkResult HaskellMlirWalkCallback(MlirOperation op, void* userData) {
  return (MlirWalkResult)hsMlirCallback1(userData, op.ptr);
}

MlirLogicalResult HaskellMlirDiagnosticHandler(MlirDiagnostic diag,
                                               void* userData) {
  MlirLogicalResult result = {(int8_t)hsMlirCallback1(userData, diag.ptr)};
  return result;
}

MlirLogicalResult HaskellMlirRewritePatternMatch(MlirRewritePattern pattern,
                                                 MlirOperation op,
                                                 MlirPatternRewriter rewriter,
                                                 void* userData) {
  (void)pattern;
  MlirLogicalResult result = {
      (int8_t)hsMlirCallback2(userData, op.ptr, rewriter.ptr)};
  return result;
}

void HaskellMlirExternalPassRun(MlirOperation op, MlirExternalPass pass,
                                void* userData) {
  hsMlirCallback2(userData, op.ptr, pass.ptr);
}

MlirConversionTargetLegality HaskellMlirLegalityCallback(MlirOperation op,
                                                         void* userData) {
  return (MlirConversionTargetLegality)hsMlirCallback1(userData, op.ptr);
}

MlirTypeConverterConversionStatus HaskellMlirTypeConversion(
    MlirType type, MlirType* converted, void* userData) {
  return (MlirTypeConverterConversionStatus)hsMlirCallback2(
      userData, (void*)type.ptr, (void*)converted);
}

MlirTypeConverterConversionStatus HaskellMlirTypeConversion1ToN(
    MlirType type, MlirTypeConverterConversionResults results, void* userData) {
  return (MlirTypeConverterConversionStatus)hsMlirCallback2(
      userData, (void*)type.ptr, results.ptr);
}

MlirValue HaskellMlirSourceMaterialization(MlirRewriterBase rewriter,
                                           MlirType outputType,
                                           intptr_t nInputs, MlirValue* inputs,
                                           MlirLocation loc, void* userData) {
  MlirValue result = {hsMlirCallbackMaterialization(
      userData, rewriter.ptr, (void*)outputType.ptr, nInputs, (void*)inputs,
      (void*)loc.ptr, NULL)};
  return result;
}

MlirValue HaskellMlirTargetMaterialization(MlirRewriterBase rewriter,
                                           MlirType outputType,
                                           intptr_t nInputs, MlirValue* inputs,
                                           MlirLocation loc,
                                           MlirType originalType,
                                           void* userData) {
  MlirValue result = {hsMlirCallbackMaterialization(
      userData, rewriter.ptr, (void*)outputType.ptr, nInputs, (void*)inputs,
      (void*)loc.ptr, (void*)originalType.ptr)};
  return result;
}

MlirLogicalResult HaskellMlirConversionPatternMatch(
    MlirConversionPattern pattern, MlirOperation op, intptr_t nOperands,
    MlirValue* operands, MlirConversionPatternRewriter rewriter,
    void* userData) {
  (void)pattern;
  MlirLogicalResult result = {(int8_t)hsMlirCallbackConversion(
      userData, op.ptr, nOperands, (void*)operands, rewriter.ptr)};
  return result;
}
|]

-- | C prototypes of the trampolines above, for use with 'C.verbatim' in
-- modules that register callbacks.
callbackDecls :: String
callbackDecls = [r|
#include "mlir-c/IR.h"
#include "mlir-c/Diagnostics.h"
#include "mlir-c/Pass.h"
#include "mlir-c/Rewrite.h"
void HaskellMlirFreeUserData(void* userData);
void* HaskellMlirCloneUserData(void* userData);
MlirWalkResult HaskellMlirWalkCallback(MlirOperation op, void* userData);
MlirLogicalResult HaskellMlirDiagnosticHandler(MlirDiagnostic diag,
                                               void* userData);
MlirLogicalResult HaskellMlirRewritePatternMatch(MlirRewritePattern pattern,
                                                 MlirOperation op,
                                                 MlirPatternRewriter rewriter,
                                                 void* userData);
void HaskellMlirExternalPassRun(MlirOperation op, MlirExternalPass pass,
                                void* userData);
MlirConversionTargetLegality HaskellMlirLegalityCallback(MlirOperation op,
                                                         void* userData);
MlirTypeConverterConversionStatus HaskellMlirTypeConversion(
    MlirType type, MlirType* converted, void* userData);
MlirTypeConverterConversionStatus HaskellMlirTypeConversion1ToN(
    MlirType type, MlirTypeConverterConversionResults results, void* userData);
MlirValue HaskellMlirSourceMaterialization(MlirRewriterBase rewriter,
                                           MlirType outputType,
                                           intptr_t nInputs, MlirValue* inputs,
                                           MlirLocation loc, void* userData);
MlirValue HaskellMlirTargetMaterialization(MlirRewriterBase rewriter,
                                           MlirType outputType,
                                           intptr_t nInputs, MlirValue* inputs,
                                           MlirLocation loc,
                                           MlirType originalType,
                                           void* userData);
MlirLogicalResult HaskellMlirConversionPatternMatch(
    MlirConversionPattern pattern, MlirOperation op, intptr_t nOperands,
    MlirValue* operands, MlirConversionPatternRewriter rewriter,
    void* userData);
|]

--------------------------------------------------------------------------------
-- User data

-- | Pass a Haskell closure to C as an opaque @void*@.
newUserData :: a -> IO (Ptr ())
newUserData f = castStablePtrToPtr <$> newStablePtr f

-- | Release user data created with 'newUserData'.
freeUserData :: Ptr () -> IO ()
freeUserData = freeStablePtr . castPtrToStablePtr @()

-- | Run an action with user data that is released afterwards. Only use this
-- when MLIR does not retain the callback beyond the call.
withUserData :: a -> (Ptr () -> IO b) -> IO b
withUserData f = bracket (newUserData f) freeUserData

--------------------------------------------------------------------------------
-- Exception propagation

-- | Storage for the first exception raised by a Haskell callback.
newtype ErrorSlot = ErrorSlot (IORef (Maybe SomeException))
                    deriving Eq

newErrorSlot :: IO ErrorSlot
newErrorSlot = ErrorSlot <$> newIORef Nothing

-- | Run a callback body, recording any exception in the slot and returning
-- the fallback value instead. Once an exception has been recorded, later
-- callbacks are not run and immediately return the fallback.
guarded :: ErrorSlot -> a -> IO a -> IO a
guarded (ErrorSlot ref) fallback action = readIORef ref >>= \case
  Just _ -> return fallback
  Nothing -> action `catch` \(e :: SomeException) -> do
    atomicModifyIORef' ref \old -> (maybe (Just e) Just old, ())
    return fallback

-- | Take and clear the exception recorded in the slot, if any.
drainErrorSlot :: ErrorSlot -> IO (Maybe SomeException)
drainErrorSlot (ErrorSlot ref) = atomicModifyIORef' ref (Nothing,)

-- | Rethrow (and clear) the exception recorded in the slot, if any.
rethrowPending :: ErrorSlot -> IO ()
rethrowPending = drainErrorSlot >=> mapM_ throwIO

-- | Run an action, then rethrow any exception recorded in the given slots.
-- All slots are cleared even if the action throws or multiple slots recorded
-- exceptions, so reused wrappers are never left poisoned. A recorded callback
-- exception takes precedence over a normal action result.
propagatingErrors :: [ErrorSlot] -> IO a -> IO a
propagatingErrors slots action = do
  result <- action `onException` mapM_ drainErrorSlot slots
  errs <- catMaybes <$> mapM drainErrorSlot slots
  case errs of
    (e:_) -> throwIO e
    [] -> return result

-- | Convert a 'LogicalResult' to the value returned by the C trampolines.
logicalResultToCInt :: LogicalResult -> C.CInt
logicalResultToCInt Success = 1
logicalResultToCInt Failure = 0
