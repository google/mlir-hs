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
Bindings to @mlir::RewriterBase@, the IR mutation interface used by rewrite
patterns, conversion patterns and standalone IR rewriters.

All mutations performed from inside a pattern must go through the rewriter
passed to the pattern, so that the driver is notified of every change.
-}
module MLIR.Native.Rewriter (
    -- * Rewriters
    RewriterBase,
    PatternRewriter,
    IsRewriter(..),
    createIRRewriter,
    createIRRewriterAt,
    destroyIRRewriter,
    withIRRewriter,
    getRewriterContext,
    -- * Insertion points
    setInsertionPointBefore,
    setInsertionPointAfter,
    setInsertionPointAfterValue,
    setInsertionPointToStart,
    setInsertionPointToEnd,
    clearInsertionPoint,
    getInsertionBlock,
    withInsertionPoint,
    -- * Creating operations
    insertOperation,
    cloneOperationAt,
    -- * Replacing and erasing
    replaceOpWithValues,
    replaceOpWithOperation,
    replaceAllUsesWith,
    eraseOp,
    eraseBlock,
    moveOpBefore,
    moveOpAfter,
    -- * In-place modification
    modifyOpInPlace,
  ) where

import qualified Language.C.Inline as C

import Control.Exception
import Control.Monad.IO.Class
import Control.Monad.Trans.Cont
import Foreign.Marshal.Alloc
import Foreign.Marshal.Array
import Foreign.Ptr
import Foreign.Storable

import MLIR.Native.FFI

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Rewrite.h"

-- | Types that can be used as a 'RewriterBase'.
class IsRewriter r where
  -- | View the rewriter through the generic 'RewriterBase' interface.
  asRewriterBase :: r -> IO RewriterBase

instance IsRewriter RewriterBase where
  asRewriterBase = return

instance IsRewriter PatternRewriter where
  asRewriterBase rw =
    [C.exp| MlirRewriterBase { mlirPatternRewriterAsBase($(MlirPatternRewriter rw)) } |]

instance IsRewriter ConversionPatternRewriter where
  asRewriterBase rw = [C.exp| MlirRewriterBase {
      mlirPatternRewriterAsBase(
          mlirConversionPatternRewriterAsPatternRewriter($(MlirConversionPatternRewriter rw)))
    } |]

--------------------------------------------------------------------------------
-- IRRewriter

-- | Create a standalone rewriter (@mlir::IRRewriter@) with no insertion point.
createIRRewriter :: Context -> IO RewriterBase
createIRRewriter ctx =
  [C.exp| MlirRewriterBase { mlirIRRewriterCreate($(MlirContext ctx)) } |]

-- | Create a standalone rewriter with its insertion point set before the
-- given operation.
createIRRewriterAt :: Operation -> IO RewriterBase
createIRRewriterAt op =
  [C.exp| MlirRewriterBase { mlirIRRewriterCreateFromOp($(MlirOperation op)) } |]

-- | Destroy a rewriter created with 'createIRRewriter' or 'createIRRewriterAt'.
destroyIRRewriter :: RewriterBase -> IO ()
destroyIRRewriter rw = [C.exp| void { mlirIRRewriterDestroy($(MlirRewriterBase rw)) } |]

-- | Run an action with a fresh standalone rewriter.
withIRRewriter :: Context -> (RewriterBase -> IO a) -> IO a
withIRRewriter ctx = bracket (createIRRewriter ctx) destroyIRRewriter

-- | Returns the context the rewriter operates in.
getRewriterContext :: IsRewriter r => r -> IO Context
getRewriterContext r = asRewriterBase r >>= \rw ->
  [C.exp| MlirContext { mlirRewriterBaseGetContext($(MlirRewriterBase rw)) } |]

--------------------------------------------------------------------------------
-- Insertion points

-- | Insert new operations right before the given operation.
setInsertionPointBefore :: IsRewriter r => r -> Operation -> IO ()
setInsertionPointBefore r op = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseSetInsertionPointBefore($(MlirRewriterBase rw), $(MlirOperation op)) } |]

-- | Insert new operations right after the given operation.
setInsertionPointAfter :: IsRewriter r => r -> Operation -> IO ()
setInsertionPointAfter r op = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseSetInsertionPointAfter($(MlirRewriterBase rw), $(MlirOperation op)) } |]

-- | Insert new operations right after the definition of the given value.
setInsertionPointAfterValue :: IsRewriter r => r -> Value -> IO ()
setInsertionPointAfterValue r v = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseSetInsertionPointAfterValue($(MlirRewriterBase rw), $(MlirValue v)) } |]

-- | Insert new operations at the start of the block.
setInsertionPointToStart :: IsRewriter r => r -> Block -> IO ()
setInsertionPointToStart r block = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseSetInsertionPointToStart($(MlirRewriterBase rw), $(MlirBlock block)) } |]

-- | Insert new operations at the end of the block.
setInsertionPointToEnd :: IsRewriter r => r -> Block -> IO ()
setInsertionPointToEnd r block = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseSetInsertionPointToEnd($(MlirRewriterBase rw), $(MlirBlock block)) } |]

-- | Unset the insertion point.
clearInsertionPoint :: IsRewriter r => r -> IO ()
clearInsertionPoint r = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseClearInsertionPoint($(MlirRewriterBase rw)) } |]

-- | Returns the block new operations are inserted into, if any.
getInsertionBlock :: IsRewriter r => r -> IO (Maybe Block)
getInsertionBlock r = asRewriterBase r >>= \rw -> nullable <$>
  [C.exp| MlirBlock { mlirRewriterBaseGetInsertionBlock($(MlirRewriterBase rw)) } |]

-- | Run an action and restore the insertion point afterwards, even if the
-- action throws. The saved block and the operation following the insertion
-- point (if any) must not be erased while the action runs.
withInsertionPoint :: IsRewriter r => r -> IO a -> IO a
withInsertionPoint r action = do
  rw <- asRewriterBase r
  let save = alloca \blockPtr -> alloca \opPtr -> do
        [C.block| void {
          MlirRewriterBaseInsertPoint ip =
              mlirRewriterBaseSaveInsertionPoint($(MlirRewriterBase rw));
          *$(MlirBlock* blockPtr) = ip.block;
          *$(MlirOperation* opPtr) = ip.operationAfter;
        } |]
        (,) <$> peek blockPtr <*> peek opPtr
      restore (block, op) = [C.block| void {
          MlirRewriterBaseInsertPoint ip = {$(MlirBlock block), $(MlirOperation op)};
          mlirRewriterBaseRestoreInsertionPoint($(MlirRewriterBase rw), ip);
        } |]
  bracket save restore (const action)

--------------------------------------------------------------------------------
-- Creating operations

-- | Insert a detached operation at the current insertion point. The rewriter
-- takes ownership of it.
insertOperation :: IsRewriter r => r -> Operation -> IO Operation
insertOperation r op = asRewriterBase r >>= \rw ->
  [C.exp| MlirOperation { mlirRewriterBaseInsert($(MlirRewriterBase rw), $(MlirOperation op)) } |]

-- | Clone an operation (including its regions) at the current insertion point.
cloneOperationAt :: IsRewriter r => r -> Operation -> IO Operation
cloneOperationAt r op = asRewriterBase r >>= \rw ->
  [C.exp| MlirOperation { mlirRewriterBaseClone($(MlirRewriterBase rw), $(MlirOperation op)) } |]

--------------------------------------------------------------------------------
-- Replacing and erasing

-- | Replace all results of the operation with the given values and erase it.
replaceOpWithValues :: IsRewriter r => r -> Operation -> [Value] -> IO ()
replaceOpWithValues r op values = do
  rw <- asRewriterBase r
  evalContT $ do
    (n, valuesPtr) <- packValues values
    liftIO [C.exp| void {
      mlirRewriterBaseReplaceOpWithValues($(MlirRewriterBase rw), $(MlirOperation op),
                                          $(intptr_t n), $(MlirValue* valuesPtr))
    } |]

-- | Replace the results of the operation with the results of another one and
-- erase it.
replaceOpWithOperation :: IsRewriter r => r -> Operation -> Operation -> IO ()
replaceOpWithOperation r op newOp = asRewriterBase r >>= \rw ->
  [C.exp| void {
    mlirRewriterBaseReplaceOpWithOperation($(MlirRewriterBase rw), $(MlirOperation op),
                                           $(MlirOperation newOp))
  } |]

-- | @replaceAllUsesWith rw from to@ makes every user of @from@ use @to@.
replaceAllUsesWith :: IsRewriter r => r -> Value -> Value -> IO ()
replaceAllUsesWith r from to = asRewriterBase r >>= \rw ->
  [C.exp| void {
    mlirRewriterBaseReplaceAllUsesWith($(MlirRewriterBase rw), $(MlirValue from), $(MlirValue to))
  } |]

-- | Erase an operation that has no remaining uses.
eraseOp :: IsRewriter r => r -> Operation -> IO ()
eraseOp r op = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseEraseOp($(MlirRewriterBase rw), $(MlirOperation op)) } |]

-- | Erase a block and all operations in it.
eraseBlock :: IsRewriter r => r -> Block -> IO ()
eraseBlock r block = asRewriterBase r >>= \rw ->
  [C.exp| void { mlirRewriterBaseEraseBlock($(MlirRewriterBase rw), $(MlirBlock block)) } |]

-- | @moveOpBefore rw op existing@ moves @op@ right before @existing@.
moveOpBefore :: IsRewriter r => r -> Operation -> Operation -> IO ()
moveOpBefore r op existing = asRewriterBase r >>= \rw ->
  [C.exp| void {
    mlirRewriterBaseMoveOpBefore($(MlirRewriterBase rw), $(MlirOperation op), $(MlirOperation existing))
  } |]

-- | @moveOpAfter rw op existing@ moves @op@ right after @existing@.
moveOpAfter :: IsRewriter r => r -> Operation -> Operation -> IO ()
moveOpAfter r op existing = asRewriterBase r >>= \rw ->
  [C.exp| void {
    mlirRewriterBaseMoveOpAfter($(MlirRewriterBase rw), $(MlirOperation op), $(MlirOperation existing))
  } |]

--------------------------------------------------------------------------------
-- In-place modification

-- | Modify an operation in place (e.g. its operands or attributes), notifying
-- the rewriter. The modification is cancelled if the action throws.
modifyOpInPlace :: IsRewriter r => r -> Operation -> IO a -> IO a
modifyOpInPlace r op action = mask \restore -> do
  rw <- asRewriterBase r
  [C.exp| void { mlirRewriterBaseStartOpModification($(MlirRewriterBase rw), $(MlirOperation op)) } |]
  result <- restore action `onException`
    [C.exp| void { mlirRewriterBaseCancelOpModification($(MlirRewriterBase rw), $(MlirOperation op)) } |]
  [C.exp| void { mlirRewriterBaseFinalizeOpModification($(MlirRewriterBase rw), $(MlirOperation op)) } |]
  return result

--------------------------------------------------------------------------------
-- Utilities

packValues :: [Value] -> ContT r IO (C.CIntPtr, Ptr Value)
packValues values = do
  ptr <- ContT $ allocaArray (length values)
  liftIO $ pokeArray ptr values
  return (fromIntegral $ length values, ptr)
