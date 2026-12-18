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

module MLIR.PassPipelineSpec where

import Test.Hspec

import Text.RawString.QQ

import qualified Data.ByteString as BS
import Data.Either

import qualified MLIR.Native as MLIR
import qualified MLIR.Native.Pass as MLIR
import MLIR.Test.Native

redundantModule :: BS.ByteString
redundantModule = [r|module {
  func.func @f(%arg0: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %0 = arith.addi %arg0, %c0 : i32
    %1 = arith.addi %arg0, %c0 : i32
    %2 = arith.muli %0, %1 : i32
    return %2 : i32
  }
}
|]

spec :: Spec
spec = describe "Pass pipelines" $ beforeAll prepareContext $ do
  it "Can parse and run a textual pipeline" \ctx ->
    withModule ctx redundantModule \m -> MLIR.withPassManager ctx \pm -> do
      opm <- MLIR.passManagerAsOpPassManager pm
      MLIR.parsePipeline opm "builtin.module(func.func(canonicalize,cse))"
        >>= (`shouldBe` Right ())
      MLIR.moduleAsOperation m >>= MLIR.runPasses pm >>= (`shouldBe` MLIR.Success)
      str <- MLIR.showModule m
      str `shouldNotContainBS` "arith.addi"
      str `shouldContainBS` "arith.muli %arg0, %arg0"

  it "Can print a pipeline" \ctx -> MLIR.withPassManager ctx \pm -> do
    opm <- MLIR.passManagerAsOpPassManager pm
    MLIR.parsePipeline opm "builtin.module(func.func(cse))" >>= (`shouldBe` Right ())
    MLIR.showPipeline opm >>= (`shouldContainBS` "func.func(cse)")

  it "Can add passes to a nested pass manager" \ctx ->
    withModule ctx redundantModule \m -> MLIR.withPassManager ctx \pm -> do
      nested <- MLIR.getNestedPassManager pm "func.func"
      MLIR.addPipeline nested "canonicalize" >>= (`shouldBe` Right ())
      MLIR.passManagerAsOpPassManager pm >>= MLIR.showPipeline
        >>= (`shouldContainBS` "func.func(canonicalize")
      MLIR.moduleAsOperation m >>= MLIR.runPasses pm >>= (`shouldBe` MLIR.Success)
      MLIR.showModule m >>= (`shouldNotContainBS` "arith.addi")

  it "Reports errors for invalid pipelines" \ctx -> MLIR.withPassManager ctx \pm -> do
    opm <- MLIR.passManagerAsOpPassManager pm
    result <- MLIR.addPipeline opm "not-a-real-pass"
    result `shouldSatisfy` isLeft
    either id (const "") result `shouldContainBS` "not-a-real-pass"

  it "Can create a pass manager anchored on a function" \ctx ->
    MLIR.withPassManagerOnOperation ctx "func.func" \pm -> do
      opm <- MLIR.passManagerAsOpPassManager pm
      MLIR.addPipeline opm "canonicalize" >>= (`shouldBe` Right ())
      MLIR.showPipeline opm >>= (`shouldContainBS` "func.func(")
