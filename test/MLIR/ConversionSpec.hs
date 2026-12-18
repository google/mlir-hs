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

module MLIR.ConversionSpec where

import Test.Hspec

import Text.RawString.QQ

import qualified Data.ByteString as BS
import qualified Data.Map as M
import Control.Exception
import Data.Maybe

import qualified MLIR.AST as AST
import MLIR.AST.Serialize (fromAST)
import qualified MLIR.Native as MLIR
import MLIR.Native.Conversion
import MLIR.Native.Diagnostics (collectDiagnostics)
import MLIR.Native.Rewrite
import MLIR.Native.Rewriter
import MLIR.Test.Native

exampleModule :: BS.ByteString
exampleModule = [r|module {
  func.func @f(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.muli %arg0, %arg1 : i32
    %1 = arith.addi %0, %arg1 : i32
    return %1 : i32
  }
}
|]

-- | Build a single-result arith operation from its AST and insert it with the
-- rewriter.
buildOp :: IsRewriter r => r -> BS.ByteString -> AST.Type -> [MLIR.Value] -> IO MLIR.Value
buildOp rewriter name resultType operands = do
  ctx <- getRewriterContext rewriter
  let names = [BS.pack [fromIntegral (97 + i)] | i <- [0 .. length operands - 1]]
      op :: AST.Operation
      op = AST.Operation name AST.UnknownLocation (AST.Explicit [resultType]) names [] [] M.empty
  nativeOp <- fromAST ctx (M.fromList (zip names operands), M.empty) op
  _ <- insertOperation rewriter nativeOp
  [result] <- MLIR.getOperationResults nativeOp
  return result

i32, i64 :: AST.Type
i32 = AST.IntegerType AST.Signless 32
i64 = AST.IntegerType AST.Signless 64

identityConversion :: TypeConverter -> IO ()
identityConversion tc = addTypeConversion tc (return . Converted)

typeString :: MLIR.Value -> IO BS.ByteString
typeString v = MLIR.getValueType v >>= MLIR.showType

mulToAdd :: ConversionPattern
mulToAdd = conversionPattern "arith.muli" \op operands rewriter -> do
  result <- buildOp rewriter "arith.addi" i32 operands
  replaceOpWithValues rewriter op [result]
  return MLIR.Success

spec :: Spec
spec = describe "Dialect conversion" $ beforeAll prepareContext $ do
  it "Converts illegal operations with Haskell patterns" \ctx ->
    withModule ctx exampleModule \m -> withTypeConverter \tc -> do
      identityConversion tc
      root <- MLIR.moduleAsOperation m
      result <- withConversionTarget ctx \target -> do
        addLegalDialect target "arith"
        addIllegalOp target "arith.muli"
        withFrozenPatternSet ctx (\set -> addConversionPattern set tc mulToAdd) \frozen ->
          applyPartialConversion root target frozen defaultConversionConfig
      result `shouldBe` MLIR.Success
      str <- MLIR.showModule m
      str `shouldNotContainBS` "arith.muli"
      str `shouldContainBS` "arith.addi %arg0, %arg1 : i32"

  it "Fails a full conversion when illegal operations remain" \ctx ->
    withModule ctx exampleModule \m -> do
      root <- MLIR.moduleAsOperation m
      (result, diags) <- collectDiagnostics ctx $ withConversionTarget ctx \target -> do
        addLegalDialect target "arith"
        addLegalDialect target "func"
        addLegalOp target "builtin.module"
        addIllegalOp target "arith.muli"
        withFrozenPatternSet ctx (const $ return ()) \frozen ->
          applyFullConversion root target frozen defaultConversionConfig
      result `shouldBe` MLIR.Failure
      diags `shouldSatisfy` (not . null)

  it "Supports dynamic legality" \ctx ->
    withModule ctx exampleModule \m -> withTypeConverter \tc -> do
      identityConversion tc
      root <- MLIR.moduleAsOperation m
      Just unit <- MLIR.parseAttribute ctx "unit"
      let isMarked op = isJust <$> MLIR.getOperationAttribute op "test.marked"
          mark = conversionPattern "arith.addi" \op _ rewriter -> do
            modifyOpInPlace rewriter op $ MLIR.setOperationAttribute op "test.marked" unit
            return MLIR.Success
      result <- withConversionTarget ctx \target -> do
        markUnknownOpDynamicallyLegal target (const $ return Legal)
        addDynamicallyLegalOp target "arith.addi" \op ->
          (\b -> if b then Legal else Illegal) <$> isMarked op
        withFrozenPatternSet ctx (\set -> addConversionPattern set tc mark) \frozen ->
          applyPartialConversion root target frozen defaultConversionConfig
      result `shouldBe` MLIR.Success
      MLIR.showModule m >>= (`shouldContainBS` "arith.addi %0, %arg1 {test.marked} : i32")

  it "Converts types with materializations" \ctx ->
    withModule ctx exampleModule \m -> withTypeConverter \tc -> do
      identityConversion tc
      Just i32Native <- MLIR.parseType ctx "i32"
      addTypeConversion tc \ty -> do
        str <- MLIR.showType ty
        if str == "i32" then Converted <$> fromAST ctx (M.empty, M.empty) i64
                        else return Declined
      addTargetMaterialization tc \rw _ inputs _ _ ->
        Just <$> buildOp rw "arith.extsi" i64 inputs
      addSourceMaterialization tc \rw _ inputs _ ->
        Just <$> buildOp rw "arith.trunci" i32 inputs
      convertType tc i32Native >>= mapM MLIR.showType >>= (`shouldBe` Just "i64")
      let widenAdd = conversionPattern "arith.addi" \op operands rewriter -> do
            result <- buildOp rewriter "arith.addi" i64 operands
            replaceOpWithValues rewriter op [result]
            return MLIR.Success
      root <- MLIR.moduleAsOperation m
      result <- withConversionTarget ctx \target -> do
        markUnknownOpDynamicallyLegal target (const $ return Legal)
        addDynamicallyLegalOp target "arith.addi" \op -> do
          [res] <- MLIR.getOperationResults op
          (\t -> if t == "i64" then Legal else Illegal) <$> typeString res
        withFrozenPatternSet ctx (\set -> addConversionPattern set tc widenAdd) \frozen ->
          applyPartialConversion root target frozen defaultConversionConfig
      result `shouldBe` MLIR.Success
      MLIR.verifyOperation root `shouldReturn` True
      str <- MLIR.showModule m
      str `shouldContainBS` "arith.extsi"
      str `shouldContainBS` ": i64"
      str `shouldContainBS` "arith.trunci"

  it "Supports 1:N type conversions" \ctx -> withTypeConverter \tc -> do
    Just tupleTy <- MLIR.parseType ctx "tuple<i32, i32>"
    Just i32Native <- MLIR.parseType ctx "i32"
    identityConversion tc
    addTypeConversion1ToN tc \ty -> do
      str <- MLIR.showType ty
      return if str == "tuple<i32, i32>" then Converted [i32Native, i32Native] else Declined
    -- convertType only reports 1:1 results.
    isNothing <$> convertType tc tupleTy `shouldReturn` True
    convertType tc i32Native >>= mapM MLIR.showType >>= (`shouldBe` Just "i32")

  it "Rethrows exceptions raised by callbacks" \ctx ->
    withModule ctx exampleModule \m -> withTypeConverter \tc -> do
      identityConversion tc
      root <- MLIR.moduleAsOperation m
      let failing = conversionPattern "arith.muli" \_ _ _ -> throwIO $ userError "conversion failed"
          run = withConversionTarget ctx \target -> do
            addIllegalOp target "arith.muli"
            withFrozenPatternSet ctx (\set -> addConversionPattern set tc failing) \frozen ->
              collectDiagnostics ctx $
                applyPartialConversion root target frozen defaultConversionConfig
      run `shouldThrow` (== userError "conversion failed")
      let legalityFails = withConversionTarget ctx \target -> do
            addDynamicallyLegalOp target "arith.muli" \_ -> throwIO $ userError "legality failed"
            withFrozenPatternSet ctx (const $ return ()) \frozen ->
              collectDiagnostics ctx $
                applyPartialConversion root target frozen defaultConversionConfig
      legalityFails `shouldThrow` (== userError "legality failed")
      -- Reusing the same TypeConverter after a callback exception must still work.
      result <- withConversionTarget ctx \target -> do
        addLegalDialect target "arith"
        addIllegalOp target "arith.muli"
        withFrozenPatternSet ctx (\set -> addConversionPattern set tc mulToAdd) \frozen ->
          applyPartialConversion root target frozen defaultConversionConfig
      result `shouldBe` MLIR.Success

  it "Rejects negative conversion pattern benefits" \ctx -> withTypeConverter \tc -> do
    let bad = (conversionPattern "arith.muli" \_ _ _ -> return MLIR.Failure) { convBenefit = -1 }
    withFrozenPatternSet ctx (\set -> addConversionPattern set tc bad) (\_ -> return ())
      `shouldThrow` anyErrorCall
