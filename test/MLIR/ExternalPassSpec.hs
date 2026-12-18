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

module MLIR.ExternalPassSpec where

import Test.Hspec

import Text.RawString.QQ

import qualified Data.ByteString as BS
import Control.Exception
import Data.IORef
import Data.List (sort)

import qualified MLIR.Native as MLIR
import qualified MLIR.Native.Pass as MLIR
import MLIR.Native.Diagnostics
import MLIR.Test.Native

twoFunctions :: BS.ByteString
twoFunctions = [r|module {
  func.func @f(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
  func.func @g(%arg0: i32) -> i32 {
    %0 = arith.addi %arg0, %arg0 : i32
    return %0 : i32
  }
}
|]

-- | Run a single external pass nested under every function of the module.
runOnFunctions :: MLIR.Context -> MLIR.Module -> MLIR.ExternalPassSpec
               -> IO MLIR.LogicalResult
runOnFunctions ctx m passSpec = MLIR.withPassManager ctx \pm -> do
  nested <- MLIR.getNestedPassManager pm "func.func"
  MLIR.createExternalPass passSpec >>= MLIR.addOwnedPassToOpPassManager nested
  MLIR.moduleAsOperation m >>= MLIR.runPasses pm

spec :: Spec
spec = describe "External passes" $ beforeAll prepareContext $ do
  it "Runs a Haskell pass on every anchored operation" \ctx ->
    withModule ctx twoFunctions \m -> do
      visited <- newIORef []
      let pass = (MLIR.externalPass "test-record-names" \op _ -> do
            Just name <- MLIR.getOperationAttribute op "sym_name"
            str <- MLIR.showAttribute name
            atomicModifyIORef' visited \xs -> (str : xs, ()))
            { MLIR.passOpName = Just "func.func" }
      runOnFunctions ctx m pass `shouldReturn` MLIR.Success
      sort <$> readIORef visited `shouldReturn` ["\"f\"", "\"g\""]

  it "Treats an empty passOpName as matching any operation" \ctx ->
    withModule ctx twoFunctions \m -> do
      visited <- newIORef (0 :: Int)
      let pass = (MLIR.externalPass "test-empty-opname" \_ _ ->
            atomicModifyIORef' visited \n -> (n + 1, ()))
            { MLIR.passOpName = Just "" }
      runOnFunctions ctx m pass `shouldReturn` MLIR.Success
      readIORef visited `shouldReturn` 2

  it "Can mutate the IR" \ctx -> withModule ctx twoFunctions \m -> do
    let pass = (MLIR.externalPass "test-mark" \op _ -> do
          Just unit <- MLIR.parseAttribute ctx "unit"
          MLIR.setOperationAttribute op "test.visited" unit)
          { MLIR.passDependentDialects = [MLIR.funcDialectHandle, MLIR.arithDialectHandle] }
    runOnFunctions ctx m pass `shouldReturn` MLIR.Success
    str <- MLIR.showModule m
    str `shouldContainBS` "attributes {test.visited}"

  it "Appears in printed pipelines" \ctx -> MLIR.withPassManager ctx \pm -> do
    nested <- MLIR.getNestedPassManager pm "func.func"
    pass <- MLIR.createExternalPass $ MLIR.externalPass "test-printed" \_ _ -> return ()
    MLIR.addOwnedPassToOpPassManager nested pass
    MLIR.passManagerAsOpPassManager pm >>= MLIR.showPipeline
      >>= (`shouldContainBS` "func.func(test-printed)")

  it "Can signal failure" \ctx -> withModule ctx twoFunctions \m -> do
    let pass = MLIR.externalPass "test-fail" \op running -> do
          name <- MLIR.getOperationAttribute op "sym_name" >>= mapM MLIR.showAttribute
          if name == Just "\"g\"" then MLIR.signalPassFailure running else return ()
    (result, _) <- collectDiagnostics ctx $ runOnFunctions ctx m pass
    result `shouldBe` MLIR.Failure

  it "Turns exceptions into pass failures with a diagnostic" \ctx ->
    withModule ctx twoFunctions \m -> do
      let pass = MLIR.externalPass "test-throw" \_ _ -> throwIO $ userError "kaboom"
      (result, diags) <- collectDiagnostics ctx $ runOnFunctions ctx m pass
      result `shouldBe` MLIR.Failure
      map diagSeverity diags `shouldSatisfy` elem Error
      mapM_ (\d -> diagMessage d `shouldContainBS` "kaboom") $
        filter ((== Error) . diagSeverity) diags
