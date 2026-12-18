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

module MLIR.IRMutationSpec where

import Test.Hspec

import Text.RawString.QQ

import qualified Data.ByteString as BS
import Control.Exception
import Control.Monad
import Data.IORef
import Data.Maybe

import qualified MLIR.Native as MLIR
import MLIR.Native.Diagnostics (collectDiagnostics)
import MLIR.Test.Native

exampleModule :: BS.ByteString
exampleModule = [r|module {
  func.func @f(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.addi %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg0 : i32
    return %1 : i32
  }
}
|]

spec :: Spec
spec = describe "IR inspection and mutation" $ beforeAll prepareContext $ do
  describe "walkOperation" $ do
    it "Visits operations in pre-order and post-order" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        collectOperationNames MLIR.PreOrder root `shouldReturn`
          ["builtin.module", "func.func", "arith.addi", "arith.muli", "func.return"]
        collectOperationNames MLIR.PostOrder root `shouldReturn`
          ["arith.addi", "arith.muli", "func.return", "func.func", "builtin.module"]

    it "Supports interrupting and skipping" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        count <- newIORef (0 :: Int)
        MLIR.walkOperation root MLIR.PreOrder \_ -> do
          modifyIORef count (+1)
          (\n -> if n == 3 then MLIR.Interrupt else MLIR.Advance) <$> readIORef count
        readIORef count `shouldReturn` 3
        names <- newIORef []
        MLIR.walkOperation root MLIR.PreOrder \op -> do
          name <- MLIR.getOperationNameString op
          modifyIORef names (name:)
          return if name == "func.func" then MLIR.Skip else MLIR.Advance
        reverse <$> readIORef names `shouldReturn` ["builtin.module", "func.func"]

    it "Rethrows exceptions from the callback" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        visited <- newIORef (0 :: Int)
        let walk = MLIR.walkOperation root MLIR.PreOrder \_ -> do
              modifyIORef visited (+1)
              throwIO $ userError "stop"
        walk `shouldThrow` (== userError "stop")
        readIORef visited `shouldReturn` 1

  describe "Operations" $ do
    it "Exposes operands, results and their types" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        mul <- findOperation root "arith.muli"
        operands <- MLIR.getOperationOperands mul
        length operands `shouldBe` 2
        results <- MLIR.getOperationResults mul
        forM_ (operands ++ results) \v ->
          MLIR.getValueType v >>= MLIR.showType >>= (`shouldBe` "i32")
        forM_ results \v -> MLIR.showValue v >>= (`shouldContainBS` "arith.muli")
        parent <- MLIR.getParentOperation mul
        mapM MLIR.getOperationNameString parent `shouldReturn` Just "func.func"
        isJust <$> MLIR.getOperationBlock mul `shouldReturn` True

    it "Can rewire operands and uses" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        add <- findOperation root "arith.addi"
        mul <- findOperation root "arith.muli"
        [arg0, arg1] <- MLIR.getOperationOperands add
        MLIR.setOperationOperand mul 1 arg1
        [addResult] <- MLIR.getOperationResults add
        MLIR.replaceAllUsesOfWith addResult arg0
        MLIR.verifyOperation root `shouldReturn` True
        MLIR.showModule m >>= (`shouldContainBS` "arith.muli %arg0, %arg1")
        MLIR.setOperationOperand mul (-1) arg0 `shouldThrow` anyErrorCall
        MLIR.setOperationOperand mul 2 arg0 `shouldThrow` anyErrorCall

    it "Can set, read and remove attributes" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        add <- findOperation root "arith.addi"
        attr <- fromJust <$> MLIR.parseAttribute ctx "42 : i32"
        MLIR.setOperationAttribute add "test.answer" attr
        MLIR.getOperationAttribute add "test.answer"
          >>= mapM MLIR.showAttribute >>= (`shouldBe` Just "42 : i32")
        MLIR.removeOperationAttribute add "test.answer" `shouldReturn` True
        MLIR.removeOperationAttribute add "test.answer" `shouldReturn` False
        isNothing <$> MLIR.getOperationAttribute add "test.answer" `shouldReturn` True

    it "Can clone, move and erase operations" \ctx ->
      withModule ctx exampleModule \m -> do
        root <- MLIR.moduleAsOperation m
        func <- findOperation root "func.func"
        copy <- MLIR.cloneOperation func
        MLIR.showOperation copy >>= (`shouldContainBS` "func.func @f")
        MLIR.destroyOperation copy
        add <- findOperation root "arith.addi"
        mul <- findOperation root "arith.muli"
        [arg0, _] <- MLIR.getOperationOperands add
        ret <- findOperation root "func.return"
        MLIR.setOperationOperand ret 0 arg0
        MLIR.removeOperationFromParent mul
        MLIR.destroyOperation mul
        MLIR.moveOperationAfter add ret
        MLIR.moveOperationBefore add ret
        MLIR.verifyOperation root `shouldReturn` True
        collectOperationNames MLIR.PreOrder root `shouldReturn`
          ["builtin.module", "func.func", "arith.addi", "func.return"]

    it "Parses and prints types and locations" \ctx -> do
      ty <- MLIR.parseType ctx "tensor<4xf32>"
      mapM MLIR.showType ty `shouldReturn` Just "tensor<4xf32>"
      (invalid, diags) <- collectDiagnostics ctx $ MLIR.parseType ctx "not a type"
      isNothing invalid `shouldBe` True
      length diags `shouldBe` 1
      loc <- MLIR.getUnknownLocation ctx
      MLIR.showLocation loc `shouldReturn` "loc(unknown)"
