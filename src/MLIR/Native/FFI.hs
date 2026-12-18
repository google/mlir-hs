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

{-# OPTIONS_HADDOCK hide #-}
module MLIR.Native.FFI where

import Foreign.Ptr
import Foreign.Storable
import qualified Language.C.Inline as C
import qualified Language.C.Types as C
import qualified Language.C.Inline.Context as C.Context

import Text.RawString.QQ

import Data.Int
import Data.Coerce
import qualified Data.Map as Map
import qualified Data.ByteString as BS
import Control.Exception (finally)
import Foreign.Marshal.Alloc
import Foreign.Marshal.Array

C.include "<string.h>"
C.include "<stdlib.h>"
C.include "mlir-c/Support.h"

C.verbatim [r|
void HaskellMlirStringCallback(MlirStringRef ref, void* ctxRaw) {
  if (ref.length == 0) return;
  void** ctx = ctxRaw;
  char** data_ptr = ctxRaw;
  size_t* size_ptr = ctx[1];
  size_t* cap_ptr = ctx[2];
  size_t old_size = *size_ptr;
  size_t new_size = old_size + ref.length;
  if (new_size > *cap_ptr) {
    size_t new_cap = *cap_ptr ? *cap_ptr : 256;
    while (new_cap < new_size) new_cap *= 2;
    char* grown = realloc(*data_ptr, new_cap);
    if (!grown) abort();
    *data_ptr = grown;
    *cap_ptr = new_cap;
  }
  memcpy((*data_ptr) + old_size, ref.data, ref.length);
  *size_ptr = new_size;
}
|]

stringCallbackDecl :: String
stringCallbackDecl = [r|
void HaskellMlirStringCallback(MlirStringRef ref, void* ctxRaw);
|]

data MlirContextObject
data MlirLocationObject
data MlirModuleObject
data MlirOperationObject
data MlirPassManagerObject
data MlirPassObject
data MlirExecutionEngineObject
data MlirTypeObject
data MlirBlockObject
data MlirRegionObject
data MlirAttributeObject
data MlirValueObject
data MlirIdentifierObject
data MlirAffineExprObject
data MlirAffineMapObject
data MlirOpPassManagerObject
data MlirExternalPassObject
data MlirDiagnosticObject
data MlirOpOperandObject
data MlirTypeIDObject
data MlirTypeIDAllocatorObject
data MlirDialectHandleObject
data MlirRewriterBaseObject
data MlirPatternRewriterObject
data MlirRewritePatternObject
data MlirRewritePatternSetObject
data MlirFrozenRewritePatternSetObject
data MlirGreedyRewriteDriverConfigObject
data MlirConversionTargetObject
data MlirConversionPatternObject
data MlirTypeConverterObject
data MlirConversionPatternRewriterObject
data MlirConversionConfigObject

-- | A native MLIR context.
newtype Context = ContextPtr (Ptr MlirContextObject)
                  deriving Storable via (Ptr ())
-- | A native MLIR pass instance.
newtype Pass = PassPtr (Ptr MlirPassObject)
               deriving Storable via (Ptr ())
-- | A native MLIR pass manager instance.
newtype PassManager = PassManagerPtr (Ptr MlirPassManagerObject)
                      deriving Storable via (Ptr ())
-- | A native MLIR location object.
newtype Location = LocationPtr (Ptr MlirLocationObject)
                   deriving Storable via (Ptr ())
-- | A native MLIR operation instance.
newtype Operation = OperationPtr (Ptr MlirOperationObject)
                    deriving Storable via (Ptr ())
-- | A native MLIR module operation.
-- Since every module is an operation, it can be converted to
-- an 'Operation' using 'MLIR.Native.moduleAsOperation'.
newtype Module = ModulePtr (Ptr MlirModuleObject)
                 deriving Storable via (Ptr ())
-- | A native MLIR execution engine.
newtype ExecutionEngine = ExecutionEnginePtr (Ptr MlirExecutionEngineObject)
                          deriving Storable via (Ptr ())
-- | A native MLIR type object.
newtype Type = TypePtr (Ptr MlirTypeObject)
               deriving Storable via (Ptr ())
-- | A native MLIR block object.
-- Every block is a list of 'Operation's.
newtype Block = BlockPtr (Ptr MlirBlockObject)
                deriving Storable via (Ptr ())
-- | A native MLIR region.
newtype Region = RegionPtr (Ptr MlirRegionObject)
                 deriving Storable via (Ptr ())
-- | A native MLIR attribute.
newtype Attribute = AttributePtr (Ptr MlirAttributeObject)
                    deriving Storable via (Ptr ())
-- | A native MLIR value object.
-- Every 'Value' is either a 'Block' argument or an output from an 'Operation'.
newtype Value = ValuePtr (Ptr MlirValueObject)
                deriving Storable via (Ptr ())
-- | A native MLIR identifier.
-- Identifiers are strings interned in the MLIR context.
newtype Identifier = IdentifierPtr (Ptr MlirIdentifierObject)
                     deriving Storable via (Ptr ())
-- | A native MLIR affine expression object.
newtype AffineExpr = AffineExprPtr (Ptr MlirAffineExprObject)
                     deriving Storable via (Ptr ())
-- | A native MLIR affine map object.
newtype AffineMap = AffineMapPtr (Ptr MlirAffineMapObject)
                    deriving Storable via (Ptr ())
-- | A native MLIR pass manager nested under a specific operation.
newtype OpPassManager = OpPassManagerPtr (Ptr MlirOpPassManagerObject)
                        deriving Storable via (Ptr ())
-- | A handle to a running external pass, used to signal pass failure.
newtype ExternalPass = ExternalPassPtr (Ptr MlirExternalPassObject)
                       deriving Storable via (Ptr ())
-- | A native MLIR diagnostic. Only valid within the diagnostic handler that
-- received it.
newtype Diagnostic = DiagnosticPtr (Ptr MlirDiagnosticObject)
                     deriving Storable via (Ptr ())
-- | A use of a 'Value' as an operand of an 'Operation'.
newtype OpOperand = OpOperandPtr (Ptr MlirOpOperandObject)
                    deriving Storable via (Ptr ())
-- | A native MLIR type identifier.
newtype TypeID = TypeIDPtr (Ptr MlirTypeIDObject)
                 deriving Storable via (Ptr ())
-- | An allocator of unique 'TypeID's.
newtype TypeIDAllocator = TypeIDAllocatorPtr (Ptr MlirTypeIDAllocatorObject)
                          deriving Storable via (Ptr ())
-- | A handle used to register or load a dialect.
newtype DialectHandle = DialectHandlePtr (Ptr MlirDialectHandleObject)
                        deriving Storable via (Ptr ())
-- | A native MLIR rewriter (@mlir::RewriterBase@).
newtype RewriterBase = RewriterBasePtr (Ptr MlirRewriterBaseObject)
                       deriving Storable via (Ptr ())
-- | A native MLIR pattern rewriter, passed to rewrite pattern callbacks.
newtype PatternRewriter = PatternRewriterPtr (Ptr MlirPatternRewriterObject)
                          deriving Storable via (Ptr ())
-- | A native MLIR rewrite pattern.
newtype RawRewritePattern = RawRewritePatternPtr (Ptr MlirRewritePatternObject)
                            deriving Storable via (Ptr ())
-- | A native MLIR rewrite pattern set.
newtype RawRewritePatternSet = RawRewritePatternSetPtr (Ptr MlirRewritePatternSetObject)
                               deriving Storable via (Ptr ())
-- | A native MLIR frozen rewrite pattern set.
newtype RawFrozenRewritePatternSet =
  RawFrozenRewritePatternSetPtr (Ptr MlirFrozenRewritePatternSetObject)
  deriving Storable via (Ptr ())
-- | A native configuration of the greedy pattern rewrite driver.
newtype GreedyRewriteDriverConfig =
  GreedyRewriteDriverConfigPtr (Ptr MlirGreedyRewriteDriverConfigObject)
  deriving Storable via (Ptr ())
-- | A native MLIR dialect conversion target.
newtype RawConversionTarget = RawConversionTargetPtr (Ptr MlirConversionTargetObject)
                              deriving Storable via (Ptr ())
-- | A native MLIR conversion pattern.
newtype RawConversionPattern = RawConversionPatternPtr (Ptr MlirConversionPatternObject)
                               deriving Storable via (Ptr ())
-- | A native MLIR type converter.
newtype RawTypeConverter = RawTypeConverterPtr (Ptr MlirTypeConverterObject)
                           deriving Storable via (Ptr ())
-- | A native MLIR conversion pattern rewriter, passed to conversion pattern
-- callbacks.
newtype ConversionPatternRewriter =
  ConversionPatternRewriterPtr (Ptr MlirConversionPatternRewriterObject)
  deriving Storable via (Ptr ())
-- | A native configuration of the dialect conversion driver.
newtype RawConversionConfig = RawConversionConfigPtr (Ptr MlirConversionConfigObject)
                              deriving Storable via (Ptr ())
data NamedAttribute  -- C structs cannot be represented in Haskell

-- | A result code for many failable MLIR operations.
-- The only valid cases are 'Success' and 'Failure'.
newtype LogicalResult = UnsafeMkLogicalResult Int8
                        deriving Storable via Int8
                        deriving Eq

instance Show LogicalResult where
  show Success = "Success"
  show Failure = "Failure"

-- | Indicates a successful completion of an MLIR operation.
pattern Success :: LogicalResult
pattern Success = UnsafeMkLogicalResult 1
-- | Indicates a failure of an MLIR operation. Inspect the diagnostics output
-- to find the cause of the issue.
pattern Failure :: LogicalResult
pattern Failure = UnsafeMkLogicalResult 0

{-# COMPLETE Success, Failure #-}

mlirCtx :: C.Context
mlirCtx = mempty {
  -- This is a lie...
  -- All of those types are really C structs that hold a single pointer, but
  -- dealing with structs is just way too complicated. For simplicity, we
  -- assume that the layout of the struct is equal to the layout of a single
  -- pointer here, but I'm not 100% sure if that's a good assumption.
  C.Context.ctxTypesTable = Map.fromList [
    (C.TypeName "MlirContext", [t|Context|])
  , (C.TypeName "MlirLocation", [t|Location|])
  , (C.TypeName "MlirModule", [t|Module|])
  , (C.TypeName "MlirOperation", [t|Operation|])
  , (C.TypeName "MlirPassManager", [t|PassManager|])
  , (C.TypeName "MlirPass", [t|Pass|])
  , (C.TypeName "MlirExecutionEngine", [t|ExecutionEngine|])
  , (C.TypeName "MlirLogicalResult", [t|LogicalResult|])
  , (C.TypeName "MlirType", [t|Type|])
  , (C.TypeName "MlirBlock", [t|Block|])
  , (C.TypeName "MlirRegion", [t|Region|])
  , (C.TypeName "MlirAttribute", [t|Attribute|])
  , (C.TypeName "MlirNamedAttribute", [t|NamedAttribute|])
  , (C.TypeName "MlirValue", [t|Value|])
  , (C.TypeName "MlirIdentifier", [t|Identifier|])
  , (C.TypeName "MlirAffineExpr", [t|AffineExpr|])
  , (C.TypeName "MlirAffineMap", [t|AffineMap|])
  , (C.TypeName "MlirOpPassManager", [t|OpPassManager|])
  , (C.TypeName "MlirExternalPass", [t|ExternalPass|])
  , (C.TypeName "MlirDiagnostic", [t|Diagnostic|])
  , (C.TypeName "MlirOpOperand", [t|OpOperand|])
  , (C.TypeName "MlirTypeID", [t|TypeID|])
  , (C.TypeName "MlirTypeIDAllocator", [t|TypeIDAllocator|])
  , (C.TypeName "MlirDialectHandle", [t|DialectHandle|])
  , (C.TypeName "MlirRewriterBase", [t|RewriterBase|])
  , (C.TypeName "MlirPatternRewriter", [t|PatternRewriter|])
  , (C.TypeName "MlirRewritePattern", [t|RawRewritePattern|])
  , (C.TypeName "MlirRewritePatternSet", [t|RawRewritePatternSet|])
  , (C.TypeName "MlirFrozenRewritePatternSet", [t|RawFrozenRewritePatternSet|])
  , (C.TypeName "MlirGreedyRewriteDriverConfig", [t|GreedyRewriteDriverConfig|])
  , (C.TypeName "MlirConversionTarget", [t|RawConversionTarget|])
  , (C.TypeName "MlirConversionPattern", [t|RawConversionPattern|])
  , (C.TypeName "MlirTypeConverter", [t|RawTypeConverter|])
  , (C.TypeName "MlirConversionPatternRewriter", [t|ConversionPatternRewriter|])
  , (C.TypeName "MlirConversionConfig", [t|RawConversionConfig|])
  ]
}

nullable :: Coercible a (Ptr ()) => a -> Maybe a
nullable x = if coerce x == nullPtr then Nothing else Just x

-- | Run an action that receives a context pointer suitable for
-- @HaskellMlirStringCallback@, and return its result together with all the
-- text the callback accumulated.
captureString :: (Ptr () -> IO a) -> IO (a, BS.ByteString)
captureString action =
  allocaArray @(Ptr ()) 3 \ctx ->
    alloca @C.CSize \sizePtr ->
      alloca @C.CSize \capPtr -> do
        poke sizePtr 0
        poke capPtr 0
        pokeElemOff ctx 0 nullPtr
        pokeElemOff ctx 1 $ castPtr sizePtr
        pokeElemOff ctx 2 $ castPtr capPtr
        (do result <- action (castPtr ctx)
            dataPtr <- castPtr <$> peek ctx
            size <- peek sizePtr
            str <- BS.packCStringLen (dataPtr, fromIntegral size)
            return (result, str)
          ) `finally` (peek ctx >>= free . castPtr)

-- | Like 'captureString', but only returns the accumulated text.
showSomething :: (Ptr () -> IO ()) -> IO BS.ByteString
showSomething action = snd <$> captureString action
