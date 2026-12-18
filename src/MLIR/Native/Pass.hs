-- Copyright 2021 Google LLC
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

module MLIR.Native.Pass (
    -- * Pass manager
    PassManager,
    OpPassManager,
    Pass,
    createPassManager,
    createPassManagerOnOperation,
    destroyPassManager,
    withPassManager,
    withPassManagerOnOperation,
    runPasses,
    addOwnedPass,
    -- * Nested pass managers and textual pipelines
    registerAllPasses,
    passManagerAsOpPassManager,
    getNestedPassManager,
    getNestedOpPassManager,
    addOwnedPassToOpPassManager,
    addPipeline,
    parsePipeline,
    showPipeline,
    -- * Instrumentation
    enableVerifier,
    enableTiming,
    PassDisplayMode(..),
    enableStatistics,
    IRPrintingConfig(..),
    defaultIRPrintingConfig,
    enableIRPrinting,
    -- * External passes
    ExternalPass,
    ExternalPassSpec(..),
    externalPass,
    signalPassFailure,
    createExternalPass,
    createExternalPassWithTypeID,
    TypeID,
    TypeIDAllocator,
    allocateTypeID,
    withTypeIDAllocator,
    DialectHandle,
    arithDialectHandle,
    funcDialectHandle,
    llvmDialectHandle,
    memrefDialectHandle,
    scfDialectHandle,
    -- * Conversion passes
    addConvertMemRefToLLVMPass,
    addConvertArithToLLVMPass,
    addConvertControlFlowToLLVMPass,
    addConvertFuncToLLVMPass,
    addConvertUBToLLVMPass,
    addConvertVectorToLLVMPass,
    addConvertReconcileUnrealizedCastsPass,
  ) where

import qualified Language.C.Inline as C
import qualified Data.ByteString as BS
import qualified Data.ByteString.Builder as BS (stringUtf8, toLazyByteString)
import qualified Data.ByteString.Lazy as BSL
import qualified Data.ByteString.Unsafe as BS
import qualified Data.Map.Strict as M

import Control.Concurrent.MVar
import Control.Exception
import Control.Monad.IO.Class
import Control.Monad.Trans.Cont
import Data.IORef
import Foreign.C.String
import Foreign.Marshal.Array
import Foreign.Marshal.Utils (copyBytes, fromBool)
import Foreign.Marshal.Alloc (free, mallocBytes)
import Foreign.Ptr
import Foreign.Storable (pokeByteOff)
import System.IO.Unsafe (unsafePerformIO)

import MLIR.Native (StringRef(..), withStringRef, getOperationLocation)
import MLIR.Native.FFI
import MLIR.Native.Callback
import MLIR.Native.Diagnostics (emitError)

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Pass.h"
C.include "mlir-c/Conversion.h"
C.include "mlir-c/RegisterEverything.h"
C.include "mlir-c/Dialect/Arith.h"
C.include "mlir-c/Dialect/Func.h"
C.include "mlir-c/Dialect/LLVM.h"
C.include "mlir-c/Dialect/MemRef.h"
C.include "mlir-c/Dialect/SCF.h"

C.verbatim stringCallbackDecl
C.verbatim callbackDecls

--------------------------------------------------------------------------------
-- Pass manager

createPassManager :: Context -> IO PassManager
createPassManager ctx =
  [C.exp| MlirPassManager { mlirPassManagerCreate($(MlirContext ctx)) } |]

-- | Create a pass manager anchored on operations with the given name (e.g.
-- @"builtin.module"@ or @"func.func"@).
createPassManagerOnOperation :: Context -> BS.ByteString -> IO PassManager
createPassManagerOnOperation ctx anchor = withStringRef anchor \(StringRef ptr len) ->
  [C.exp| MlirPassManager {
    mlirPassManagerCreateOnOperation($(MlirContext ctx),
                                     (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

destroyPassManager :: PassManager -> IO ()
destroyPassManager pm =
  [C.exp| void { mlirPassManagerDestroy($(MlirPassManager pm)) } |]

withPassManager :: Context -> (PassManager -> IO a) -> IO a
withPassManager ctx = bracket (createPassManager ctx) destroyPassManager

-- | Run an action with a pass manager anchored on operations with the given
-- name, destroying it afterwards.
withPassManagerOnOperation :: Context -> BS.ByteString -> (PassManager -> IO a) -> IO a
withPassManagerOnOperation ctx anchor =
  bracket (createPassManagerOnOperation ctx anchor) destroyPassManager

runPasses :: PassManager -> Operation -> IO LogicalResult
runPasses pm op =
  [C.exp| MlirLogicalResult { mlirPassManagerRunOnOp($(MlirPassManager pm), $(MlirOperation op)) } |]

-- | Add a pass to the top level of the pass manager, transferring ownership.
addOwnedPass :: PassManager -> Pass -> IO ()
addOwnedPass pm pass =
  [C.exp| void { mlirPassManagerAddOwnedPass($(MlirPassManager pm), $(MlirPass pass)) } |]

--------------------------------------------------------------------------------
-- Nested pass managers and textual pipelines

-- | Register all upstream MLIR passes in the global registry, so that they
-- can be referenced from textual pipelines. Safe to call more than once.
registerAllPasses :: IO ()
registerAllPasses = [C.exp| void { mlirRegisterAllPasses() } |]

-- | View the top level of a pass manager as an 'OpPassManager'.
passManagerAsOpPassManager :: PassManager -> IO OpPassManager
passManagerAsOpPassManager pm =
  [C.exp| MlirOpPassManager { mlirPassManagerGetAsOpPassManager($(MlirPassManager pm)) } |]

-- | Returns the pass manager nested under the top level for operations with
-- the given name, creating it if necessary.
getNestedPassManager :: PassManager -> BS.ByteString -> IO OpPassManager
getNestedPassManager pm name = withStringRef name \(StringRef ptr len) ->
  [C.exp| MlirOpPassManager {
    mlirPassManagerGetNestedUnder($(MlirPassManager pm),
                                  (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Like 'getNestedPassManager', but nests under an 'OpPassManager'.
getNestedOpPassManager :: OpPassManager -> BS.ByteString -> IO OpPassManager
getNestedOpPassManager opm name = withStringRef name \(StringRef ptr len) ->
  [C.exp| MlirOpPassManager {
    mlirOpPassManagerGetNestedUnder($(MlirOpPassManager opm),
                                    (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Add a pass to an 'OpPassManager', transferring ownership.
addOwnedPassToOpPassManager :: OpPassManager -> Pass -> IO ()
addOwnedPassToOpPassManager opm pass =
  [C.exp| void { mlirOpPassManagerAddOwnedPass($(MlirOpPassManager opm), $(MlirPass pass)) } |]

-- | Append the passes of a textual pipeline (e.g. @"canonicalize,cse"@ or
-- @"func.func(canonicalize)"@) to the pass manager. On failure, returns the
-- error message produced by the pipeline parser.
addPipeline :: OpPassManager -> BS.ByteString -> IO (Either BS.ByteString ())
addPipeline opm pipeline = withStringRef pipeline \(StringRef ptr len) ->
  toEither <$> captureString \ctx -> [C.exp| MlirLogicalResult {
    mlirOpPassManagerAddPipeline($(MlirOpPassManager opm),
                                 (MlirStringRef){$(char* ptr), $(size_t len)},
                                 HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | Parse a full textual pipeline anchored on the pass manager operation
-- (e.g. @"builtin.module(func.func(canonicalize,cse))"@) and add it to the
-- pass manager. On failure, returns the error message.
parsePipeline :: OpPassManager -> BS.ByteString -> IO (Either BS.ByteString ())
parsePipeline opm pipeline = withStringRef pipeline \(StringRef ptr len) ->
  toEither <$> captureString \ctx -> [C.exp| MlirLogicalResult {
    mlirParsePassPipeline($(MlirOpPassManager opm),
                          (MlirStringRef){$(char* ptr), $(size_t len)},
                          HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | Render the pipeline held by the pass manager in textual form.
showPipeline :: OpPassManager -> IO BS.ByteString
showPipeline opm = showSomething \ctx -> [C.exp| void {
    mlirPrintPassPipeline($(MlirOpPassManager opm), HaskellMlirStringCallback, $(void* ctx))
  } |]

toEither :: (LogicalResult, BS.ByteString) -> Either BS.ByteString ()
toEither (Success, _) = Right ()
toEither (Failure, err) = Left err

--------------------------------------------------------------------------------
-- Instrumentation

-- | Enable or disable verification of the IR after each pass (on by default).
enableVerifier :: PassManager -> Bool -> IO ()
enableVerifier pm enable = do
  let nativeEnable = fromBool enable
  [C.exp| void { mlirPassManagerEnableVerifier($(MlirPassManager pm), $(bool nativeEnable)) } |]

-- | Report pass timing to standard error when the pass manager is destroyed.
enableTiming :: PassManager -> IO ()
enableTiming pm = [C.exp| void { mlirPassManagerEnableTiming($(MlirPassManager pm)) } |]

-- | How pass statistics are displayed.
data PassDisplayMode = DisplayList | DisplayPipeline
                       deriving (Eq, Show)

-- | Report pass statistics to standard error when the pass manager is
-- destroyed.
enableStatistics :: PassManager -> PassDisplayMode -> IO ()
enableStatistics pm mode = do
  let nativeMode = case mode of DisplayList -> 0; DisplayPipeline -> 1
  [C.exp| void {
    mlirPassManagerEnableStatistics($(MlirPassManager pm),
                                    (MlirPassDisplayMode)$(int nativeMode))
  } |]

-- | Options for 'enableIRPrinting'.
data IRPrintingConfig = IRPrintingConfig
  { printBeforeAll          :: Bool
  , printAfterAll           :: Bool
  , printModuleScope        :: Bool
  , printAfterOnlyOnChange  :: Bool
  , printAfterOnlyOnFailure :: Bool
  } deriving (Eq, Show)

-- | Print the IR after every pass, without module scope.
defaultIRPrintingConfig :: IRPrintingConfig
defaultIRPrintingConfig = IRPrintingConfig
  { printBeforeAll = False
  , printAfterAll = True
  , printModuleScope = False
  , printAfterOnlyOnChange = False
  , printAfterOnlyOnFailure = False
  }

-- | Print the IR to standard error around passes.
enableIRPrinting :: PassManager -> IRPrintingConfig -> IO ()
enableIRPrinting pm IRPrintingConfig{..} = do
  let before = fromBool printBeforeAll
      after = fromBool printAfterAll
      moduleScope = fromBool printModuleScope
      onChange = fromBool printAfterOnlyOnChange
      onFailure = fromBool printAfterOnlyOnFailure
  [C.block| void {
    MlirOpPrintingFlags flags = mlirOpPrintingFlagsCreate();
    mlirPassManagerEnableIRPrinting($(MlirPassManager pm),
                                    $(bool before), $(bool after),
                                    $(bool moduleScope), $(bool onChange),
                                    $(bool onFailure), flags,
                                    mlirStringRefCreate(NULL, 0));
    mlirOpPrintingFlagsDestroy(flags);
  } |]

--------------------------------------------------------------------------------
-- External passes

-- | A pass implemented in Haskell.
data ExternalPassSpec = ExternalPassSpec
  { passName              :: BS.ByteString
    -- ^ Human-readable name of the pass.
  , passArgument          :: BS.ByteString
    -- ^ Command-line style argument, as shown in printed pipelines.
  , passDescription       :: BS.ByteString
  , passOpName            :: Maybe BS.ByteString
    -- ^ Name of the operation the pass runs on, or 'Nothing' for any
    -- operation. Because MLIR stores a non-owning reference to this name,
    -- each distinct non-empty name is interned once for the lifetime of the
    -- process.
  , passDependentDialects :: [DialectHandle]
    -- ^ Dialects whose operations the pass may create.
  , passRun               :: Operation -> ExternalPass -> IO ()
    -- ^ Run the pass on an operation. Call 'signalPassFailure' to fail.
  }

-- | A pass with the given argument (also used as its name) that runs on any
-- operation.
externalPass :: BS.ByteString -> (Operation -> ExternalPass -> IO ()) -> ExternalPassSpec
externalPass argument = ExternalPassSpec argument argument "" Nothing []

-- | Mark the currently running external pass as failed.
signalPassFailure :: ExternalPass -> IO ()
signalPassFailure pass =
  [C.exp| void { mlirExternalPassSignalFailure($(MlirExternalPass pass)) } |]

-- | Create a pass with a freshly allocated 'TypeID'. Ownership must be
-- transferred to a pass manager with 'addOwnedPass' or
-- 'addOwnedPassToOpPassManager' (MLIR's C API provides no standalone pass
-- destructor).
--
-- The run callback may be invoked concurrently on several operations, and
-- from threads not created by the Haskell runtime, when the context has
-- multithreading enabled (see 'MLIR.Native.enableMultithreading').
-- If it throws, an error diagnostic with the exception message is emitted at
-- the operation's location and the pass fails.
createExternalPass :: ExternalPassSpec -> IO Pass
createExternalPass spec = do
  typeId <- withMVar globalTypeIDAllocator allocateTypeID
  createExternalPassWithTypeID typeId spec

-- | Like 'createExternalPass', but with an explicit pass 'TypeID'. Instances
-- sharing a 'TypeID' are considered the same pass by MLIR.
createExternalPassWithTypeID :: TypeID -> ExternalPassSpec -> IO Pass
createExternalPassWithTypeID typeId ExternalPassSpec{..} = do
  -- MLIR keeps a reference to (rather than a copy of) the op name.
  opName <- maybe (return (nullPtr, 0)) internString passOpName
  let (opNamePtr, opNameLen) = opName
      callback :: Callback2
      callback op pass = do
        let operation = OperationPtr $ castPtr op
            externalPassHandle = ExternalPassPtr $ castPtr pass
        passRun operation externalPassHandle `catch` \(e :: SomeException) -> do
          loc <- getOperationLocation operation
          emitError loc $ BSL.toStrict $ BS.toLazyByteString $ BS.stringUtf8 $
            "Haskell exception in pass: " <> displayException e
          signalPassFailure externalPassHandle
        return 0
  evalContT $ do
    (namePtr, nameLen) <- byteStringRef passName
    (argPtr, argLen) <- byteStringRef passArgument
    (descPtr, descLen) <- byteStringRef passDescription
    (numDeps, depsPtr) <- do
      ptr <- ContT $ withArray passDependentDialects
      return (fromIntegral $ length passDependentDialects, ptr)
    liftIO $ mask_ $ do
      userData <- newUserData callback
      [C.block| MlirPass {
        MlirExternalPassCallbacks callbacks = {
          NULL, HaskellMlirFreeUserData, NULL, HaskellMlirCloneUserData,
          HaskellMlirExternalPassRun};
        return mlirCreateExternalPass(
            $(MlirTypeID typeId),
            mlirStringRefCreate($(const char* namePtr), $(size_t nameLen)),
            mlirStringRefCreate($(const char* argPtr), $(size_t argLen)),
            mlirStringRefCreate($(const char* descPtr), $(size_t descLen)),
            mlirStringRefCreate($(const char* opNamePtr), $(size_t opNameLen)),
            $(intptr_t numDeps), $(MlirDialectHandle* depsPtr),
            callbacks, $(void* userData));
      } |]
  where
    byteStringRef bs = do
      (ptr, len) <- ContT $ BS.unsafeUseAsCStringLen bs
      return (ptr, fromIntegral len :: C.CSize)

-- | Allocate a new unique 'TypeID'. It remains valid until the allocator is
-- destroyed.
allocateTypeID :: TypeIDAllocator -> IO TypeID
allocateTypeID allocator =
  [C.exp| MlirTypeID { mlirTypeIDAllocatorAllocateTypeID($(MlirTypeIDAllocator allocator)) } |]

-- | Run an action with a 'TypeIDAllocator'. All 'TypeID's allocated from it
-- (and passes using them) must not be used after it is destroyed.
withTypeIDAllocator :: (TypeIDAllocator -> IO a) -> IO a
withTypeIDAllocator = bracket
  [C.exp| MlirTypeIDAllocator { mlirTypeIDAllocatorCreate() } |]
  (\a -> [C.exp| void { mlirTypeIDAllocatorDestroy($(MlirTypeIDAllocator a)) } |])

-- | A process-wide allocator used by 'createExternalPass', protected by an
-- 'MVar' because @mlir::TypeIDAllocator::allocate@ is not thread-safe.
globalTypeIDAllocator :: MVar TypeIDAllocator
globalTypeIDAllocator = unsafePerformIO $
  [C.exp| MlirTypeIDAllocator { mlirTypeIDAllocatorCreate() } |] >>= newMVar
{-# NOINLINE globalTypeIDAllocator #-}

-- | Interned, never freed copies of operation names referenced by passes.
internedStrings :: IORef (M.Map BS.ByteString (CString, C.CSize))
internedStrings = unsafePerformIO $ newIORef M.empty
{-# NOINLINE internedStrings #-}

internString :: BS.ByteString -> IO (CString, C.CSize)
internString str | BS.null str = return (nullPtr, 0)
internString str = mask_ $ do
  existing <- M.lookup str <$> readIORef internedStrings
  case existing of
    Just interned -> return interned
    Nothing -> do
      let len = BS.length str
      copy <- mallocBytes (len + 1)
      BS.unsafeUseAsCString str \src -> copyBytes copy src len
      pokeByteOff copy len (0 :: C.CChar)
      let interned = (copy, fromIntegral len)
      res <- atomicModifyIORef' internedStrings \m -> case M.lookup str m of
        Just other -> (m, Left other)
        Nothing ->
          let m' = M.insert str interned m
          in m' `seq` (m', Right interned)
      case res of
        Left other -> free copy >> return other
        Right inserted -> return inserted

-- | Dialect handles commonly needed as 'passDependentDialects'.
arithDialectHandle, funcDialectHandle, llvmDialectHandle,
  memrefDialectHandle, scfDialectHandle :: DialectHandle
arithDialectHandle = unsafePerformIO [C.exp| MlirDialectHandle { mlirGetDialectHandle__arith__() } |]
{-# NOINLINE arithDialectHandle #-}
funcDialectHandle = unsafePerformIO [C.exp| MlirDialectHandle { mlirGetDialectHandle__func__() } |]
{-# NOINLINE funcDialectHandle #-}
llvmDialectHandle = unsafePerformIO [C.exp| MlirDialectHandle { mlirGetDialectHandle__llvm__() } |]
{-# NOINLINE llvmDialectHandle #-}
memrefDialectHandle = unsafePerformIO [C.exp| MlirDialectHandle { mlirGetDialectHandle__memref__() } |]
{-# NOINLINE memrefDialectHandle #-}
scfDialectHandle = unsafePerformIO [C.exp| MlirDialectHandle { mlirGetDialectHandle__scf__() } |]
{-# NOINLINE scfDialectHandle #-}

--------------------------------------------------------------------------------
-- Transform passes

--------------------------------------------------------------------------------
-- Conversion passes

addConvertMemRefToLLVMPass :: PassManager -> IO ()
addConvertMemRefToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionFinalizeMemRefToLLVMConversionPass())
  } |]

addConvertArithToLLVMPass :: PassManager -> IO ()
addConvertArithToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionArithToLLVMConversionPass())
  } |]

addConvertControlFlowToLLVMPass :: PassManager -> IO ()
addConvertControlFlowToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionConvertControlFlowToLLVMPass())
  } |]

addConvertFuncToLLVMPass :: PassManager -> IO ()
addConvertFuncToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionConvertFuncToLLVMPass())
  } |]

addConvertUBToLLVMPass :: PassManager -> IO ()
addConvertUBToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionUBToLLVMConversionPass())
  } |]

addConvertVectorToLLVMPass :: PassManager -> IO ()
addConvertVectorToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionConvertVectorToLLVMPass())
  } |]

addConvertReconcileUnrealizedCastsPass :: PassManager -> IO ()
addConvertReconcileUnrealizedCastsPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionReconcileUnrealizedCastsPass())
  } |]
