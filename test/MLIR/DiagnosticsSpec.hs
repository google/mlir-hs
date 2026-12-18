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

module MLIR.DiagnosticsSpec where

import Test.Hspec

import Control.Exception
import Control.Monad
import qualified Data.ByteString as BS
import Data.IORef
import Data.Maybe

import qualified MLIR.Native as MLIR
import MLIR.Native.Diagnostics
import MLIR.Test.Native

spec :: Spec
spec = describe "Diagnostics" $ beforeAll prepareContext $ do
  it "Captures parser errors" \ctx -> do
    (parsed, diags) <- collectDiagnostics ctx $
      MLIR.withStringRef "this is not mlir" \ref ->
        MLIR.withParsedModule ctx ref (return . isJust)
    parsed `shouldBe` False
    map diagSeverity diags `shouldBe` [Error]
    map diagMessage diags `shouldSatisfy` all (not . BS.null)

  it "Captures emitted diagnostics with their locations" \ctx -> do
    loc <- MLIR.withStringRef "file.mlir" \file ->
      MLIR.getFileLineColLocation ctx file 3 7
    ((), diags) <- collectDiagnostics ctx do
      emitWarning loc "careful"
      emitError loc "boom"
    map diagSeverity diags `shouldBe` [Warning, Error]
    map diagMessage diags `shouldBe` ["careful", "boom"]
    map diagLocation diags `shouldSatisfy` all (/= "")
    forM_ diags \d -> diagLocation d `shouldContainBS` "file.mlir\":3:7"

  it "Passes unhandled diagnostics to outer handlers" \ctx -> do
    loc <- MLIR.getUnknownLocation ctx
    seen <- newIORef (0 :: Int)
    ((), diags) <- collectDiagnostics ctx $
      withDiagnosticHandler ctx (\_ -> modifyIORef seen (+1) >> return MLIR.Failure) $
        emitRemark loc "hello"
    readIORef seen `shouldReturn` 1
    map diagMessage diags `shouldBe` ["hello"]

  it "Rethrows exceptions raised by handlers" \ctx -> do
    loc <- MLIR.getUnknownLocation ctx
    result <- try $ collectDiagnostics ctx $
      withDiagnosticHandler ctx (\_ -> throwIO $ userError "handler failed") $
        emitError loc "boom"
    case result of
      Left (e :: IOException) -> show e `shouldContain` "handler failed"
      Right _ -> expectationFailure "expected the handler exception"
