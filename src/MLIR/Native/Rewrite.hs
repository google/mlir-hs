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
Rewrite patterns implemented in Haskell, pattern sets and the greedy pattern
rewrite driver.

@
addToMul :: RewritePattern
addToMul = rewritePattern "arith.addi" \\op rewriter -> do
  ...
  replaceOpWithOperation rewriter op newOp
  return Success

withFrozenPatterns ctx [addToMul] \\patterns ->
  applyPatternsGreedily moduleOp patterns defaultGreedyConfig
@

Exceptions thrown by a pattern make it fail to match, stop all further
Haskell callbacks of the pattern set, and are rethrown by the driver
function once MLIR returns.
-}
module MLIR.Native.Rewrite (
    -- * Patterns
    RewritePattern(..),
    rewritePattern,
    -- * Pattern sets
    RewritePatternSet,
    createRewritePatternSet,
    destroyRewritePatternSet,
    addRewritePattern,
    FrozenRewritePatternSet,
    freezeRewritePatternSet,
    destroyFrozenRewritePatternSet,
    withFrozenPatternSet,
    withFrozenPatterns,
    -- ** Declarative patterns
    createPDLPatternSet,
    withFrozenPDLPatterns,
    -- * Greedy driver
    GreedyConfig(..),
    Strictness(..),
    RegionSimplificationLevel(..),
    defaultGreedyConfig,
    applyPatternsGreedily,
    walkAndApplyPatterns,
    -- * Internal
    addRawRewritePattern,
    frozenRawSet,
    frozenErrorSlots,
    patternSetErrorSlot,
    addPatternSetErrorSlot,
    rawPatternSet,
    withStrings,
  ) where

import qualified Data.ByteString as BS
import qualified Data.ByteString.Unsafe as BS
import qualified Language.C.Inline as C

import Control.Exception (bracket, mask_, onException)
import Control.Monad
import Control.Monad.IO.Class
import Control.Monad.Trans.Cont
import Data.IORef
import Data.Int
import Foreign.Marshal.Array
import Foreign.Marshal.Utils (fromBool)
import Foreign.Ptr

import MLIR.Native.FFI
import MLIR.Native.Callback

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Rewrite.h"

C.verbatim callbackDecls

--------------------------------------------------------------------------------
-- Patterns

-- | A rewrite pattern implemented in Haskell, rooted at a single operation
-- name (like @mlir::OpRewritePattern@).
data RewritePattern = RewritePattern
  { patternRootName     :: BS.ByteString
    -- ^ Name of the operations the pattern applies to, e.g. @"arith.addi"@.
  , patternBenefit      :: Int
    -- ^ Patterns with a higher benefit are tried first.
  , patternGeneratedOps :: [BS.ByteString]
    -- ^ Names of operations the pattern may create (used by some drivers).
  , patternMatchAndRewrite :: Operation -> PatternRewriter -> IO LogicalResult
    -- ^ Return 'Failure' without modifying the IR if the pattern does not
    -- apply. All IR changes must go through the 'PatternRewriter'.
  }

-- | A pattern with benefit 1 and no declared generated operations.
rewritePattern :: BS.ByteString
               -> (Operation -> PatternRewriter -> IO LogicalResult)
               -> RewritePattern
rewritePattern root = RewritePattern root 1 []

--------------------------------------------------------------------------------
-- Pattern sets

-- | A mutable set of rewrite patterns.
data RewritePatternSet = RewritePatternSet
  { rawPatternSet        :: RawRewritePatternSet
    -- ^ The underlying native pattern set.
  , patternSetErrorSlot  :: ErrorSlot
    -- ^ Receives exceptions thrown by Haskell patterns in this set.
  , patternSetExtraSlots :: IORef [ErrorSlot]
  }

-- | An immutable, optimized set of rewrite patterns ready to be applied.
data FrozenRewritePatternSet = FrozenRewritePatternSet
  { frozenRawSet     :: RawFrozenRewritePatternSet
    -- ^ The underlying native frozen pattern set.
  , frozenErrorSlots :: [ErrorSlot]
    -- ^ Slots checked for pending exceptions after applying the patterns.
  }

-- | Create an empty pattern set.
createRewritePatternSet :: Context -> IO RewritePatternSet
createRewritePatternSet ctx = do
  raw <- [C.exp| MlirRewritePatternSet { mlirRewritePatternSetCreate($(MlirContext ctx)) } |]
  RewritePatternSet raw <$> newErrorSlot <*> newIORef []

-- | Destroy a pattern set that has not been frozen.
destroyRewritePatternSet :: RewritePatternSet -> IO ()
destroyRewritePatternSet set = do
  let raw = rawPatternSet set
  [C.exp| void { mlirRewritePatternSetDestroy($(MlirRewritePatternSet raw)) } |]

-- | Register an additional error slot whose exceptions should be rethrown by
-- drivers applying this set (used by the conversion bindings).
addPatternSetErrorSlot :: RewritePatternSet -> ErrorSlot -> IO ()
addPatternSetErrorSlot set slot = modifyIORef' (patternSetExtraSlots set) \slots ->
  if slot `elem` slots then slots else slot : slots

-- | Transfer ownership of a native pattern to the set.
addRawRewritePattern :: RewritePatternSet -> RawRewritePattern -> IO ()
addRawRewritePattern set rawPattern = do
  let raw = rawPatternSet set
  [C.exp| void {
    mlirRewritePatternSetAdd($(MlirRewritePatternSet raw), $(MlirRewritePattern rawPattern))
  } |]

-- | Add a Haskell pattern to the set.
addRewritePattern :: RewritePatternSet -> RewritePattern -> IO ()
addRewritePattern set RewritePattern{..} = do
  when (patternBenefit < 0) $
    error $ "addRewritePattern: patternBenefit must be non-negative, got " <> show patternBenefit
  let raw = rawPatternSet set
      slot = patternSetErrorSlot set
      callback :: Callback2
      callback op rewriter = guarded slot 0 $ logicalResultToCInt <$>
        patternMatchAndRewrite (OperationPtr $ castPtr op) (PatternRewriterPtr $ castPtr rewriter)
      benefit = fromIntegral patternBenefit
  evalContT $ do
    (rootPtr, rootLen) <- ContT $ BS.unsafeUseAsCStringLen patternRootName
    let rootLenC = fromIntegral rootLen
    (numGenerated, generatedPtrs, generatedLens) <- withStrings patternGeneratedOps
    -- The pattern owns the user data from here on and frees it on destruction.
    liftIO $ mask_ $ do
      userData <- newUserData callback
      [C.block| void {
        intptr_t n = $(intptr_t numGenerated);
        MlirStringRef generated[n > 0 ? n : 1];
        for (intptr_t i = 0; i < n; ++i)
          generated[i] = mlirStringRefCreate($(const char** generatedPtrs)[i],
                                             $(size_t* generatedLens)[i]);
        MlirRewritePatternCallbacks callbacks = {
          NULL, HaskellMlirFreeUserData, HaskellMlirRewritePatternMatch};
        MlirRewritePattern pattern = mlirOpRewritePatternCreate(
            mlirStringRefCreate($(const char* rootPtr), $(size_t rootLenC)),
            $(unsigned benefit),
            mlirRewritePatternSetGetContext($(MlirRewritePatternSet raw)),
            callbacks, $(void* userData), (size_t)n, generated);
        mlirRewritePatternSetAdd($(MlirRewritePatternSet raw), pattern);
      } |]

-- | Create a pattern set from the PDL patterns (@pdl.pattern@ operations) in
-- a module. The module is consumed: it is owned by the pattern set from now
-- on and must not be destroyed by the caller. Haskell patterns can be added
-- to the resulting set as usual.
createPDLPatternSet :: Module -> IO RewritePatternSet
createPDLPatternSet m = do
  raw <- [C.block| MlirRewritePatternSet {
    MlirPDLPatternModule pdl = mlirPDLPatternModuleFromModule($(MlirModule m));
    MlirRewritePatternSet set = mlirRewritePatternSetFromPDLPatternModule(pdl);
    mlirPDLPatternModuleDestroy(pdl);
    return set;
  } |]
  RewritePatternSet raw <$> newErrorSlot <*> newIORef []

-- | Freeze the PDL patterns defined in a module and run an action with them,
-- destroying the frozen set afterwards. The module is consumed (do not pair
-- with 'MLIR.Native.withParsedModule').
withFrozenPDLPatterns :: Module -> (FrozenRewritePatternSet -> IO a) -> IO a
withFrozenPDLPatterns m = bracket create destroyFrozenRewritePatternSet
  where
    create = createPDLPatternSet m >>= freezeRewritePatternSet

-- | Freeze the patterns. The original set is consumed and must not be used
-- or destroyed afterwards.
freezeRewritePatternSet :: RewritePatternSet -> IO FrozenRewritePatternSet
freezeRewritePatternSet set = do
  let raw = rawPatternSet set
  extra <- readIORef (patternSetExtraSlots set)
  frozen <- [C.block| MlirFrozenRewritePatternSet {
    MlirFrozenRewritePatternSet f = mlirFreezeRewritePattern($(MlirRewritePatternSet raw));
    mlirRewritePatternSetDestroy($(MlirRewritePatternSet raw));
    return f;
  } |]
  return $ FrozenRewritePatternSet frozen (patternSetErrorSlot set : extra)

-- | Destroy a frozen pattern set, releasing all its patterns.
destroyFrozenRewritePatternSet :: FrozenRewritePatternSet -> IO ()
destroyFrozenRewritePatternSet frozen = do
  let raw = frozenRawSet frozen
  [C.exp| void { mlirFrozenRewritePatternSetDestroy($(MlirFrozenRewritePatternSet raw)) } |]

-- | Populate a fresh pattern set, freeze it, and run an action with it.
withFrozenPatternSet :: Context
                     -> (RewritePatternSet -> IO ())
                     -> (FrozenRewritePatternSet -> IO a)
                     -> IO a
withFrozenPatternSet ctx populate =
  bracket create destroyFrozenRewritePatternSet
  where
    create = do
      set <- createRewritePatternSet ctx
      populate set `onException` destroyRewritePatternSet set
      freezeRewritePatternSet set

-- | Run an action with a frozen set of Haskell patterns.
withFrozenPatterns :: Context -> [RewritePattern] -> (FrozenRewritePatternSet -> IO a) -> IO a
withFrozenPatterns ctx patterns =
  withFrozenPatternSet ctx \set -> mapM_ (addRewritePattern set) patterns

--------------------------------------------------------------------------------
-- Greedy driver

-- | Which operations the greedy driver may rewrite.
data Strictness
  = AnyOp               -- ^ Any operation, including newly created ones.
  | ExistingAndNewOps   -- ^ Pre-existing operations and ones created by patterns.
  | ExistingOps         -- ^ Only operations that existed when the driver started.
  deriving (Eq, Show, Enum, Bounded)

-- | How aggressively regions are simplified after rewriting.
data RegionSimplificationLevel
  = SimplifyDisabled
  | SimplifyNormal
  | SimplifyAggressive
  deriving (Eq, Show, Enum, Bounded)

-- | Configuration of 'applyPatternsGreedily'. 'Nothing' keeps the MLIR
-- default for that option.
data GreedyConfig = GreedyConfig
  { maxIterations           :: Maybe Int
  , maxNumRewrites          :: Maybe Int
  , useTopDownTraversal     :: Maybe Bool
  , enableFolding           :: Maybe Bool
  , strictness              :: Maybe Strictness
  , regionSimplification    :: Maybe RegionSimplificationLevel
  , enableConstantCSE       :: Maybe Bool
  } deriving (Eq, Show)

-- | Use the MLIR defaults for every option.
defaultGreedyConfig :: GreedyConfig
defaultGreedyConfig =
  GreedyConfig Nothing Nothing Nothing Nothing Nothing Nothing Nothing

withGreedyConfig :: GreedyConfig -> (GreedyRewriteDriverConfig -> IO a) -> IO a
withGreedyConfig GreedyConfig{..} action = bracket create destroy \config -> do
  forM_ maxIterations \n -> do
    let nativeN = fromIntegral n :: Int64
    [C.exp| void { mlirGreedyRewriteDriverConfigSetMaxIterations(
      $(MlirGreedyRewriteDriverConfig config), $(int64_t nativeN)) } |]
  forM_ maxNumRewrites \n -> do
    let nativeN = fromIntegral n :: Int64
    [C.exp| void { mlirGreedyRewriteDriverConfigSetMaxNumRewrites(
      $(MlirGreedyRewriteDriverConfig config), $(int64_t nativeN)) } |]
  forM_ useTopDownTraversal \b -> do
    let nativeB = fromBool b
    [C.exp| void { mlirGreedyRewriteDriverConfigSetUseTopDownTraversal(
      $(MlirGreedyRewriteDriverConfig config), $(bool nativeB)) } |]
  forM_ enableFolding \b -> do
    let nativeB = fromBool b
    [C.exp| void { mlirGreedyRewriteDriverConfigEnableFolding(
      $(MlirGreedyRewriteDriverConfig config), $(bool nativeB)) } |]
  forM_ strictness \s -> do
    let nativeS = fromIntegral (fromEnum s)
    [C.exp| void { mlirGreedyRewriteDriverConfigSetStrictness(
      $(MlirGreedyRewriteDriverConfig config), (MlirGreedyRewriteStrictness)$(int nativeS)) } |]
  forM_ regionSimplification \l -> do
    let nativeL = fromIntegral (fromEnum l)
    [C.exp| void { mlirGreedyRewriteDriverConfigSetRegionSimplificationLevel(
      $(MlirGreedyRewriteDriverConfig config), (MlirGreedySimplifyRegionLevel)$(int nativeL)) } |]
  forM_ enableConstantCSE \b -> do
    let nativeB = fromBool b
    [C.exp| void { mlirGreedyRewriteDriverConfigEnableConstantCSE(
      $(MlirGreedyRewriteDriverConfig config), $(bool nativeB)) } |]
  action config
  where
    create = [C.exp| MlirGreedyRewriteDriverConfig { mlirGreedyRewriteDriverConfigCreate() } |]
    destroy config = [C.exp| void {
      mlirGreedyRewriteDriverConfigDestroy($(MlirGreedyRewriteDriverConfig config)) } |]

-- | Apply the patterns (and fold operations) in all regions nested under the
-- operation until a fixpoint is reached. Returns 'Failure' if the rewrite did
-- not converge within the configured limits.
applyPatternsGreedily :: Operation -> FrozenRewritePatternSet -> GreedyConfig -> IO LogicalResult
applyPatternsGreedily op frozen cfg = withGreedyConfig cfg \config -> do
  let raw = frozenRawSet frozen
  propagatingErrors (frozenErrorSlots frozen) [C.exp| MlirLogicalResult {
    mlirApplyPatternsAndFoldGreedilyWithOp($(MlirOperation op),
                                           $(MlirFrozenRewritePatternSet raw),
                                           $(MlirGreedyRewriteDriverConfig config))
  } |]

-- | Apply the patterns in a single post-order walk, without folding or
-- iterating to a fixpoint.
walkAndApplyPatterns :: Operation -> FrozenRewritePatternSet -> IO ()
walkAndApplyPatterns op frozen = do
  let raw = frozenRawSet frozen
  propagatingErrors (frozenErrorSlots frozen) [C.exp| void {
    mlirWalkAndApplyPatterns($(MlirOperation op), $(MlirFrozenRewritePatternSet raw))
  } |]

--------------------------------------------------------------------------------
-- Utilities

-- | Marshal a list of 'BS.ByteString's to parallel pointer and length arrays
-- for C @MlirStringRef@ construction.
withStrings :: [BS.ByteString] -> ContT r IO (C.CIntPtr, Ptr (Ptr C.CChar), Ptr C.CSize)
withStrings strs = do
  cstrs <- mapM (ContT . BS.unsafeUseAsCStringLen) strs
  ptrs <- ContT $ withArray (map fst cstrs)
  lens <- ContT $ withArray (map (fromIntegral . snd) cstrs)
  return (fromIntegral $ length strs, ptrs, lens)
