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

{-|
Bindings to the MLIR dialect conversion framework: conversion targets with
static and dynamic legality, type converters with materializations, and
conversion patterns implemented in Haskell.

Conversion patterns are added to an ordinary
'MLIR.Native.Rewrite.RewritePatternSet' and applied with
'applyPartialConversion' or 'applyFullConversion'.

A t'TypeConverter' must outlive every pattern set containing patterns that
use it, and a t'ConversionTarget' must outlive the conversion it is used in.
Exceptions thrown by any of the Haskell callbacks are rethrown by the
conversion driver function once MLIR returns.
-}
module MLIR.Native.Conversion (
    -- * Conversion targets
    ConversionTarget,
    Legality(..),
    createConversionTarget,
    destroyConversionTarget,
    withConversionTarget,
    addLegalOp,
    addIllegalOp,
    addLegalDialect,
    addIllegalDialect,
    addDynamicallyLegalOp,
    addDynamicallyLegalDialect,
    markOpRecursivelyLegal,
    markUnknownOpDynamicallyLegal,
    -- * Type converters
    TypeConverter,
    TypeConversion(..),
    createTypeConverter,
    destroyTypeConverter,
    withTypeConverter,
    addTypeConversion,
    addTypeConversion1ToN,
    convertType,
    addSourceMaterialization,
    addTargetMaterialization,
    -- * Conversion patterns
    ConversionPatternRewriter,
    ConversionPattern(..),
    conversionPattern,
    addConversionPattern,
    convertRegionTypes,
    -- * Drivers
    ConversionConfig(..),
    FoldingMode(..),
    defaultConversionConfig,
    applyPartialConversion,
    applyFullConversion,
  ) where

import qualified Data.ByteString as BS
import qualified Data.ByteString.Unsafe as BS
import qualified Language.C.Inline as C

import Control.Exception (bracket, mask_)
import Control.Monad
import Control.Monad.IO.Class
import Control.Monad.Trans.Cont
import Data.IORef
import Foreign.Marshal.Array
import Foreign.Marshal.Utils (fromBool)
import Foreign.Ptr
import Foreign.Storable

import MLIR.Native.FFI
import MLIR.Native.Callback
import MLIR.Native.Rewrite

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Rewrite.h"

C.verbatim callbackDecls

-- | Callback state owned by a Haskell wrapper object rather than by MLIR.
data Callbacks = Callbacks
  { callbacksUserData :: IORef [Ptr ()]
  , callbacksErrors   :: ErrorSlot
  }

newCallbacks :: IO Callbacks
newCallbacks = Callbacks <$> newIORef [] <*> newErrorSlot

-- | Allocate user data that lives as long as the owning wrapper.
registerUserData :: Callbacks -> a -> IO (Ptr ())
registerUserData cbs f = mask_ $ do
  userData <- newUserData f
  modifyIORef' (callbacksUserData cbs) (userData:)
  return userData

freeCallbacks :: Callbacks -> IO ()
freeCallbacks cbs = readIORef (callbacksUserData cbs) >>= mapM_ freeUserData

withName :: BS.ByteString -> (Ptr C.CChar -> C.CSize -> IO a) -> IO a
withName name f = BS.unsafeUseAsCStringLen name \(ptr, len) -> f ptr (fromIntegral len)

--------------------------------------------------------------------------------
-- Conversion targets

-- | Describes which operations are legal after a conversion.
data ConversionTarget = ConversionTarget
  { targetRaw       :: RawConversionTarget
  , targetCallbacks :: Callbacks
  }

-- | The legality of an operation, as decided by a dynamic legality callback.
data Legality = Legal | Illegal | NoOpinion
                deriving (Eq, Show, Enum, Bounded)

-- | Create a conversion target with no legality rules.
createConversionTarget :: Context -> IO ConversionTarget
createConversionTarget ctx = ConversionTarget
  <$> [C.exp| MlirConversionTarget { mlirConversionTargetCreate($(MlirContext ctx)) } |]
  <*> newCallbacks

-- | Destroy a conversion target and release its callbacks.
destroyConversionTarget :: ConversionTarget -> IO ()
destroyConversionTarget target = do
  let raw = targetRaw target
  [C.exp| void { mlirConversionTargetDestroy($(MlirConversionTarget raw)) } |]
  freeCallbacks (targetCallbacks target)

-- | Run an action with a fresh conversion target.
withConversionTarget :: Context -> (ConversionTarget -> IO a) -> IO a
withConversionTarget ctx = bracket (createConversionTarget ctx) destroyConversionTarget

-- | Mark operations with the given name as legal.
addLegalOp :: ConversionTarget -> BS.ByteString -> IO ()
addLegalOp target name = withName name \ptr len -> do
  let raw = targetRaw target
  [C.exp| void { mlirConversionTargetAddLegalOp($(MlirConversionTarget raw),
      mlirStringRefCreate($(const char* ptr), $(size_t len))) } |]

-- | Mark operations with the given name as illegal.
addIllegalOp :: ConversionTarget -> BS.ByteString -> IO ()
addIllegalOp target name = withName name \ptr len -> do
  let raw = targetRaw target
  [C.exp| void { mlirConversionTargetAddIllegalOp($(MlirConversionTarget raw),
      mlirStringRefCreate($(const char* ptr), $(size_t len))) } |]

-- | Mark all operations of the dialect with the given namespace as legal.
addLegalDialect :: ConversionTarget -> BS.ByteString -> IO ()
addLegalDialect target name = withName name \ptr len -> do
  let raw = targetRaw target
  [C.exp| void { mlirConversionTargetAddLegalDialect($(MlirConversionTarget raw),
      mlirStringRefCreate($(const char* ptr), $(size_t len))) } |]

-- | Mark all operations of the dialect with the given namespace as illegal.
addIllegalDialect :: ConversionTarget -> BS.ByteString -> IO ()
addIllegalDialect target name = withName name \ptr len -> do
  let raw = targetRaw target
  [C.exp| void { mlirConversionTargetAddIllegalDialect($(MlirConversionTarget raw),
      mlirStringRefCreate($(const char* ptr), $(size_t len))) } |]

legalityCallback :: ConversionTarget -> (Operation -> IO Legality) -> IO (Ptr ())
legalityCallback target f = do
  let cbs = targetCallbacks target
      callback :: Callback1
      callback op = guarded (callbacksErrors cbs) (fromIntegral $ fromEnum Illegal) $
        fromIntegral . fromEnum <$> f (OperationPtr $ castPtr op)
  registerUserData cbs callback

-- | Decide the legality of operations with the given name per instance.
addDynamicallyLegalOp :: ConversionTarget -> BS.ByteString -> (Operation -> IO Legality) -> IO ()
addDynamicallyLegalOp target name f = withName name \ptr len -> do
  let raw = targetRaw target
  userData <- legalityCallback target f
  [C.exp| void { mlirConversionTargetAddDynamicallyLegalOp($(MlirConversionTarget raw),
      mlirStringRefCreate($(const char* ptr), $(size_t len)),
      HaskellMlirLegalityCallback, $(void* userData)) } |]

-- | Decide the legality of operations of the given dialect per instance.
addDynamicallyLegalDialect :: ConversionTarget -> BS.ByteString -> (Operation -> IO Legality) -> IO ()
addDynamicallyLegalDialect target name f = withName name \ptr len -> do
  let raw = targetRaw target
  userData <- legalityCallback target f
  [C.exp| void { mlirConversionTargetAddDynamicallyLegalDialect($(MlirConversionTarget raw),
      mlirStringRefCreate($(const char* ptr), $(size_t len)),
      HaskellMlirLegalityCallback, $(void* userData)) } |]

-- | Treat operations nested in (legal) operations with the given name as
-- legal. The optional callback restricts this to some instances.
markOpRecursivelyLegal :: ConversionTarget -> BS.ByteString -> Maybe (Operation -> IO Legality) -> IO ()
markOpRecursivelyLegal target name mf = withName name \ptr len -> do
  let raw = targetRaw target
  case mf of
    Nothing -> [C.exp| void { mlirConversionTargetMarkOpRecursivelyLegal(
        $(MlirConversionTarget raw), mlirStringRefCreate($(const char* ptr), $(size_t len)),
        NULL, NULL) } |]
    Just f -> do
      userData <- legalityCallback target f
      [C.exp| void { mlirConversionTargetMarkOpRecursivelyLegal(
        $(MlirConversionTarget raw), mlirStringRefCreate($(const char* ptr), $(size_t len)),
        HaskellMlirLegalityCallback, $(void* userData)) } |]

-- | Decide the legality of operations not covered by any other rule.
markUnknownOpDynamicallyLegal :: ConversionTarget -> (Operation -> IO Legality) -> IO ()
markUnknownOpDynamicallyLegal target f = do
  let raw = targetRaw target
  userData <- legalityCallback target f
  [C.exp| void { mlirConversionTargetMarkUnknownOpDynamicallyLegal(
      $(MlirConversionTarget raw), HaskellMlirLegalityCallback, $(void* userData)) } |]

--------------------------------------------------------------------------------
-- Type converters

-- | Converts types during a dialect conversion.
data TypeConverter = TypeConverter
  { converterRaw       :: RawTypeConverter
  , converterCallbacks :: Callbacks
  }

-- | The outcome of a type conversion function.
data TypeConversion a
  = Converted a       -- ^ The type converts to the given result.
  | ConversionFailed  -- ^ The type cannot be converted; stop trying.
  | Declined          -- ^ Let the next registered conversion decide.
  deriving (Eq, Show)

-- | Create a type converter with no conversions.
createTypeConverter :: IO TypeConverter
createTypeConverter = TypeConverter
  <$> [C.exp| MlirTypeConverter { mlirTypeConverterCreate() } |]
  <*> newCallbacks

-- | Destroy a type converter and release its callbacks.
destroyTypeConverter :: TypeConverter -> IO ()
destroyTypeConverter tc = do
  let raw = converterRaw tc
  [C.exp| void { mlirTypeConverterDestroy($(MlirTypeConverter raw)) } |]
  freeCallbacks (converterCallbacks tc)

-- | Run an action with a fresh type converter.
withTypeConverter :: (TypeConverter -> IO a) -> IO a
withTypeConverter = bracket createTypeConverter destroyTypeConverter

conversionStatus :: TypeConversion a -> C.CInt
conversionStatus = \case
  Converted _ -> 0
  ConversionFailed -> 1
  Declined -> 2

-- | Register a 1:1 type conversion. Conversions registered later are tried
-- first.
addTypeConversion :: TypeConverter -> (Type -> IO (TypeConversion Type)) -> IO ()
addTypeConversion tc f = do
  let raw = converterRaw tc
      cbs = converterCallbacks tc
      callback :: Callback2
      callback ty out = guarded (callbacksErrors cbs) 1 do
        result <- f (TypePtr $ castPtr ty)
        case result of
          Converted converted -> poke (castPtr out) converted
          _ -> return ()
        return $ conversionStatus result
  userData <- registerUserData cbs callback
  [C.exp| void { mlirTypeConverterAddConversion($(MlirTypeConverter raw),
      HaskellMlirTypeConversion, $(void* userData)) } |]

-- | Register a 1:N type conversion (an empty list erases the type).
addTypeConversion1ToN :: TypeConverter -> (Type -> IO (TypeConversion [Type])) -> IO ()
addTypeConversion1ToN tc f = do
  let raw = converterRaw tc
      cbs = converterCallbacks tc
      callback :: Callback2
      callback ty results = guarded (callbacksErrors cbs) 1 do
        result <- f (TypePtr $ castPtr ty)
        case result of
          Converted types -> forM_ types \t -> [C.exp| void {
              mlirTypeConverterConversionResultsAppend(
                  (MlirTypeConverterConversionResults){$(void* results)}, $(MlirType t))
            } |]
          _ -> return ()
        return $ conversionStatus result
  userData <- registerUserData cbs callback
  [C.exp| void { mlirTypeConverterAdd1ToNConversion($(MlirTypeConverter raw),
      HaskellMlirTypeConversion1ToN, $(void* userData)) } |]

-- | Convert a type to exactly one type. Returns 'Nothing' on failure or if
-- the type converts to zero or several types.
convertType :: TypeConverter -> Type -> IO (Maybe Type)
convertType tc ty = do
  let raw = converterRaw tc
  propagatingErrors [callbacksErrors $ converterCallbacks tc] $ nullable <$>
    [C.exp| MlirType { mlirTypeConverterConvertType($(MlirTypeConverter raw), $(MlirType ty)) } |]

materializationCallback :: Callbacks
                        -> (RewriterBase -> Type -> [Value] -> Location -> Maybe Type -> IO (Maybe Value))
                        -> CallbackMaterialization
materializationCallback cbs f rw ty n inputs loc origTy =
  guarded (callbacksErrors cbs) nullPtr do
    values <- peekArray (fromIntegral n) (castPtr inputs)
    result <- f (RewriterBasePtr $ castPtr rw) (TypePtr $ castPtr ty) values
                (LocationPtr $ castPtr loc) (nullable $ TypePtr $ castPtr origTy)
    return $ maybe nullPtr (\(ValuePtr p) -> castPtr p) result

-- | Register a function that converts values of converted types back to an
-- original type (@rewriter outputType inputs location@). Create operations
-- with the rewriter; return 'Nothing' if not applicable.
addSourceMaterialization :: TypeConverter
                         -> (RewriterBase -> Type -> [Value] -> Location -> IO (Maybe Value))
                         -> IO ()
addSourceMaterialization tc f = do
  let raw = converterRaw tc
      cbs = converterCallbacks tc
  userData <- registerUserData cbs $
    materializationCallback cbs \rw ty vs loc _ -> f rw ty vs loc
  [C.exp| void { mlirTypeConverterAddSourceMaterialization($(MlirTypeConverter raw),
      HaskellMlirSourceMaterialization, $(void* userData)) } |]

-- | Register a function that converts values to a converted type
-- (@rewriter outputType inputs location originalType@).
addTargetMaterialization :: TypeConverter
                         -> (RewriterBase -> Type -> [Value] -> Location -> Maybe Type -> IO (Maybe Value))
                         -> IO ()
addTargetMaterialization tc f = do
  let raw = converterRaw tc
      cbs = converterCallbacks tc
  userData <- registerUserData cbs $ materializationCallback cbs f
  [C.exp| void { mlirTypeConverterAddTargetMaterialization($(MlirTypeConverter raw),
      HaskellMlirTargetMaterialization, $(void* userData)) } |]

--------------------------------------------------------------------------------
-- Conversion patterns

-- | A conversion pattern implemented in Haskell (like
-- @mlir::OpConversionPattern@).
data ConversionPattern = ConversionPattern
  { convRootName     :: BS.ByteString
  , convBenefit      :: Int
  , convGeneratedOps :: [BS.ByteString]
  , convMatchAndRewrite :: Operation -> [Value] -> ConversionPatternRewriter -> IO LogicalResult
    -- ^ Receives the operation and its operands already converted by the
    -- type converter. All IR changes must go through the rewriter.
  }

-- | A conversion pattern with benefit 1 and no declared generated operations.
conversionPattern :: BS.ByteString
                  -> (Operation -> [Value] -> ConversionPatternRewriter -> IO LogicalResult)
                  -> ConversionPattern
conversionPattern root = ConversionPattern root 1 []

-- | Add a conversion pattern using the given type converter to the set.
addConversionPattern :: RewritePatternSet -> TypeConverter -> ConversionPattern -> IO ()
addConversionPattern set tc ConversionPattern{..} = do
  when (convBenefit < 0) $
    error $ "addConversionPattern: convBenefit must be non-negative, got " <> show convBenefit
  addPatternSetErrorSlot set (callbacksErrors $ converterCallbacks tc)
  let raw = rawPatternSet set
      tcRaw = converterRaw tc
      slot = patternSetErrorSlot set
      benefit = fromIntegral convBenefit
      callback :: CallbackConversion
      callback op n operands rw = guarded slot 0 do
        values <- peekArray (fromIntegral n) (castPtr operands)
        logicalResultToCInt <$> convMatchAndRewrite (OperationPtr $ castPtr op) values
                                                    (ConversionPatternRewriterPtr $ castPtr rw)
  evalContT $ do
    (rootPtr, rootLen) <- ContT $ BS.unsafeUseAsCStringLen convRootName
    let rootLenC = fromIntegral rootLen
    (numGenerated, generatedPtrs, generatedLens) <- withStrings convGeneratedOps
    -- The pattern owns the user data from here on and frees it on destruction.
    liftIO $ mask_ $ do
      userData <- newUserData callback
      [C.block| void {
        intptr_t n = $(intptr_t numGenerated);
        MlirStringRef generated[n > 0 ? n : 1];
        for (intptr_t i = 0; i < n; ++i)
          generated[i] = mlirStringRefCreate($(const char** generatedPtrs)[i],
                                             $(size_t* generatedLens)[i]);
        MlirConversionPatternCallbacks callbacks = {
          NULL, HaskellMlirFreeUserData, HaskellMlirConversionPatternMatch, NULL};
        MlirConversionPattern pattern = mlirOpConversionPatternCreate(
            mlirStringRefCreate($(const char* rootPtr), $(size_t rootLenC)),
            $(unsigned benefit),
            mlirRewritePatternSetGetContext($(MlirRewritePatternSet raw)),
            $(MlirTypeConverter tcRaw), callbacks, $(void* userData),
            (size_t)n, generated);
        mlirRewritePatternSetAdd($(MlirRewritePatternSet raw),
                                 mlirConversionPatternAsRewritePattern(pattern));
      } |]

-- | Convert the block argument types of all blocks in the region.
convertRegionTypes :: ConversionPatternRewriter -> Region -> TypeConverter -> IO LogicalResult
convertRegionTypes rw region tc = do
  let tcRaw = converterRaw tc
  [C.exp| MlirLogicalResult { mlirConversionPatternRewriterConvertRegionTypes(
      $(MlirConversionPatternRewriter rw), $(MlirRegion region), $(MlirTypeConverter tcRaw)) } |]

--------------------------------------------------------------------------------
-- Drivers

-- | When the conversion driver tries to fold operations.
data FoldingMode = FoldNever | FoldBeforePatterns | FoldAfterPatterns
                   deriving (Eq, Show, Enum, Bounded)

-- | Configuration of the conversion driver. 'Nothing' keeps the MLIR default.
data ConversionConfig = ConversionConfig
  { foldingMode           :: Maybe FoldingMode
  , buildMaterializations :: Maybe Bool
  } deriving (Eq, Show)

-- | Use the MLIR defaults for every option.
defaultConversionConfig :: ConversionConfig
defaultConversionConfig = ConversionConfig Nothing Nothing

withConversionConfig :: ConversionConfig -> (RawConversionConfig -> IO a) -> IO a
withConversionConfig ConversionConfig{..} action = bracket create destroy \config -> do
  forM_ foldingMode \mode -> do
    let nativeMode = fromIntegral (fromEnum mode)
    [C.exp| void { mlirConversionConfigSetFoldingMode($(MlirConversionConfig config),
        (MlirDialectConversionFoldingMode)$(int nativeMode)) } |]
  forM_ buildMaterializations \enable -> do
    let nativeEnable = fromBool enable
    [C.exp| void { mlirConversionConfigEnableBuildMaterializations(
        $(MlirConversionConfig config), $(bool nativeEnable)) } |]
  action config
  where
    create = [C.exp| MlirConversionConfig { mlirConversionConfigCreate() } |]
    destroy config = [C.exp| void { mlirConversionConfigDestroy($(MlirConversionConfig config)) } |]

-- | Convert the operations nested in the given one that the target deems
-- illegal, leaving operations without a matching pattern untouched.
applyPartialConversion :: Operation -> ConversionTarget -> FrozenRewritePatternSet
                       -> ConversionConfig -> IO LogicalResult
applyPartialConversion op target frozen cfg = withConversionConfig cfg \config -> do
  let targetPtr = targetRaw target
      patterns = frozenRawSet frozen
  propagatingErrors (frozenErrorSlots frozen ++ [callbacksErrors $ targetCallbacks target])
    [C.exp| MlirLogicalResult { mlirApplyPartialConversion($(MlirOperation op),
        $(MlirConversionTarget targetPtr), $(MlirFrozenRewritePatternSet patterns),
        $(MlirConversionConfig config)) } |]

-- | Convert all operations nested in the given one; fails if any operation
-- remains illegal or is not explicitly legal.
applyFullConversion :: Operation -> ConversionTarget -> FrozenRewritePatternSet
                    -> ConversionConfig -> IO LogicalResult
applyFullConversion op target frozen cfg = withConversionConfig cfg \config -> do
  let targetPtr = targetRaw target
      patterns = frozenRawSet frozen
  propagatingErrors (frozenErrorSlots frozen ++ [callbacksErrors $ targetCallbacks target])
    [C.exp| MlirLogicalResult { mlirApplyFullConversion($(MlirOperation op),
        $(MlirConversionTarget targetPtr), $(MlirFrozenRewritePatternSet patterns),
        $(MlirConversionConfig config)) } |]
