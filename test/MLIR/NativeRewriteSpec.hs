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

module MLIR.NativeRewriteSpec where

import Test.Hspec

import Text.RawString.QQ

import qualified Data.ByteString as BS
import qualified Data.Map as M
import Control.Exception
import Data.IORef
import Data.Maybe

import qualified MLIR.AST as AST
import MLIR.AST.Serialize (fromAST)
import qualified MLIR.Native as MLIR
import MLIR.Native.Rewrite
import MLIR.Native.Rewriter
import MLIR.Test.Native

exampleModule :: BS.ByteString
exampleModule = [r|module {
  func.func @f(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.muli %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg1 : i32
    return %1 : i32
  }
}
|]

pdlModule :: BS.ByteString
pdlModule = [r|module {
  pdl.pattern : benefit(1) {
    %type = pdl.type : i32
    %a = pdl.operand
    %b = pdl.operand
    %op = pdl.operation "arith.muli"(%a, %b : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    pdl.rewrite %op {
      %new = pdl.operation "arith.subi"(%a, %b : !pdl.value, !pdl.value) -> (%type : !pdl.type)
      pdl.replace %op with %new
    }
  }
}
|]

i32 :: AST.Type
i32 = AST.IntegerType AST.Signless 32

-- | Replaces @arith.muli a, b@ with @arith.addi a, b@, building the new
-- operation from its AST description.
mulToAdd :: RewritePattern
mulToAdd = rewritePattern "arith.muli" \op rewriter -> do
  ctx <- MLIR.getContext op
  [a, b] <- MLIR.getOperationOperands op
  let env = (M.fromList [("a", a), ("b", b)], M.empty)
  let addOp :: AST.Operation
      addOp = AST.Operation
        "arith.addi" AST.UnknownLocation (AST.Explicit [i32]) ["a", "b"] [] [] M.empty
  newOp <- fromAST ctx env addOp
  _ <- insertOperation rewriter newOp
  replaceOpWithOperation rewriter op newOp
  return MLIR.Success

applyToModule :: MLIR.Context -> BS.ByteString -> [RewritePattern] -> GreedyConfig
              -> IO (MLIR.LogicalResult, BS.ByteString)
applyToModule ctx src patterns cfg = withModule ctx src \m -> do
  root <- MLIR.moduleAsOperation m
  result <- withFrozenPatterns ctx patterns \frozen ->
    applyPatternsGreedily root frozen cfg
  (result,) <$> MLIR.showModule m

spec :: Spec
spec = describe "Native rewrite patterns" $ beforeAll prepareContext $ do
  it "Applies Haskell patterns with the greedy driver" \ctx -> do
    (result, str) <- applyToModule ctx exampleModule [mulToAdd] defaultGreedyConfig
    result `shouldBe` MLIR.Success
    str `shouldNotContainBS` "arith.muli"
    str `shouldContainBS` "arith.addi %arg0, %arg1"

  it "Only invokes patterns on their root operation" \ctx -> do
    seen <- newIORef []
    let spy = rewritePattern "func.return" \op _ -> do
          MLIR.getOperationNameString op >>= \n -> modifyIORef seen (n:)
          return MLIR.Failure
    (result, _) <- applyToModule ctx exampleModule [spy] defaultGreedyConfig
    result `shouldBe` MLIR.Success
    readIORef seen `shouldReturn` ["func.return"]

  it "Supports in-place modification and replacing with values" \ctx -> do
    let markOnce = rewritePattern "arith.muli" \op rewriter -> do
          marked <- isJust <$> MLIR.getOperationAttribute op "test.marked"
          if marked then return MLIR.Failure else do
            Just unit <- MLIR.parseAttribute ctx "unit"
            modifyOpInPlace rewriter op $ MLIR.setOperationAttribute op "test.marked" unit
            return MLIR.Success
        -- arith.muli %x, %arg1 where %x is itself a product: forward %x.
        dropOuter = (rewritePattern "arith.muli" \op rewriter -> do
          [lhs, _] <- MLIR.getOperationOperands op
          lhsStr <- MLIR.showValue lhs
          if "arith.muli" `BS.isInfixOf` lhsStr
            then replaceOpWithValues rewriter op [lhs] >> return MLIR.Success
            else return MLIR.Failure) { patternBenefit = 2 }
    (result, str) <- applyToModule ctx exampleModule [markOnce, dropOuter] defaultGreedyConfig
    result `shouldBe` MLIR.Success
    str `shouldContainBS` "arith.muli %arg0, %arg1 {test.marked}"
    str `shouldContainBS` "return %0 : i32"

  it "Reports non-convergence" \ctx -> do
    let forever = rewritePattern "arith.muli" \op rewriter -> do
          Just unit <- MLIR.parseAttribute ctx "unit"
          modifyOpInPlace rewriter op $ MLIR.setOperationAttribute op "test.marked" unit
          return MLIR.Success
        -- Modified ops are re-queued within an iteration, so bound rewrites.
        cfg = defaultGreedyConfig { maxNumRewrites = Just 10 }
    (result, _) <- applyToModule ctx exampleModule [forever] cfg
    result `shouldBe` MLIR.Failure

  it "Rethrows exceptions raised by patterns" \ctx -> do
    let failing = rewritePattern "arith.muli" \_ _ -> throwIO $ userError "pattern failed"
    applyToModule ctx exampleModule [failing] defaultGreedyConfig
      `shouldThrow` (== userError "pattern failed")

  it "Can apply patterns in a single walk" \ctx -> withModule ctx exampleModule \m -> do
    root <- MLIR.moduleAsOperation m
    withFrozenPatterns ctx [mulToAdd] (walkAndApplyPatterns root)
    MLIR.showModule m >>= (`shouldNotContainBS` "arith.muli")

  it "Can load PDL patterns" \ctx -> withModule ctx exampleModule \m -> do
    root <- MLIR.moduleAsOperation m
    patternModule <- MLIR.withStringRef pdlModule (MLIR.parseModule ctx)
    result <- withFrozenPDLPatterns (fromJust patternModule) \frozen ->
      applyPatternsGreedily root frozen defaultGreedyConfig
    result `shouldBe` MLIR.Success
    str <- MLIR.showModule m
    str `shouldNotContainBS` "arith.muli"
    str `shouldContainBS` "arith.subi %arg0, %arg1"

  it "Rejects negative pattern benefits" \ctx -> do
    let bad = (rewritePattern "arith.muli" \_ _ -> return MLIR.Failure) { patternBenefit = -1 }
    withFrozenPatterns ctx [bad] (\_ -> return ()) `shouldThrow` anyErrorCall

  it "Can rewrite IR with a standalone rewriter" \ctx -> withModule ctx exampleModule \m -> do
    root <- MLIR.moduleAsOperation m
    mul <- findOperation root "arith.muli"
    withIRRewriter ctx \rewriter -> do
      setInsertionPointBefore rewriter mul
      copy <- cloneOperationAt rewriter mul
      withInsertionPoint rewriter do
        clearInsertionPoint rewriter
        isNothing <$> getInsertionBlock rewriter `shouldReturn` True
      isJust <$> getInsertionBlock rewriter `shouldReturn` True
      [copyResult] <- MLIR.getOperationResults copy
      [mulResult] <- MLIR.getOperationResults mul
      replaceAllUsesWith rewriter mulResult copyResult
      eraseOp rewriter mul
    MLIR.verifyOperation root `shouldReturn` True
    collectOperationNames MLIR.PreOrder root `shouldReturn`
      ["builtin.module", "func.func", "arith.muli", "arith.muli", "func.return"]
