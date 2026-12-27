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

module MLIR.BuilderSpec where

import Test.Hspec

import Control.Monad.Identity
import Control.Exception (evaluate)

import MLIR.AST
import MLIR.AST.Builder
import MLIR.AST.Serialize
import qualified Data.ByteString as BS
import qualified MLIR.AST.Dialect.Arith as Arith
import qualified MLIR.AST.Dialect.ControlFlow as Cf
import qualified MLIR.AST.Dialect.Func as Func
import qualified MLIR.AST.Dialect.LLVM as LLVM
import qualified MLIR.Native as MLIR


verifyAndDump :: Operation -> Expectation
verifyAndDump op =
  MLIR.withContext \ctx -> do
    MLIR.registerAllDialects ctx
    nativeOp <- fromAST ctx (mempty, mempty) op
    MLIR.dump nativeOp
    MLIR.verifyOperation nativeOp >>= (`shouldBe` True)


spec :: Spec
spec = do
  describe "Builder API" $ do
    let combineFunc name ty combine =
          buildSimpleFunction name [ty] NoAttrs do
            x <- blockArgument ty
            y <- blockArgument ty
            z <- combine x y
            Func.return [z]

    it "Can construct a simple add function" $ do
      let m = runIdentity $ buildModule $ combineFunc "add" Float32Type Arith.addf
      verifyAndDump m

    it "Can construct a module with two simple functions" $ do
      let m = runIdentity $ buildModule $ do
                combineFunc "add_fp32" Float32Type Arith.addf
                combineFunc "add_fp64" Float64Type Arith.addf
      verifyAndDump m

    it "Can loop blocks with MonadFix" $ do
      let f32 = Float32Type
      let i1  = IntegerType Signless 1
      let m = runIdentity $ buildModule $ do
                buildFunction "one_shot_loop" [f32] NoAttrs mdo
                  _entry <- buildBlock do
                    false <- Arith.constant i1 $ IntegerAttr i1 0
                    Cf.br header [false]
                  header <- buildBlock do
                    isDone <- blockArgument i1
                    result <- Arith.constant f32 $ FloatAttr f32 1234.0
                    Cf.cond_br isDone exit [result] body [result]
                  body <- buildBlock do
                    _ <- blockArgument f32
                    true <- Arith.constant i1 $ IntegerAttr i1 1
                    Cf.br header [true]
                  exit <- buildBlock do
                    result <- blockArgument f32
                    Func.return [result]
                  endOfRegion
      verifyAndDump m

    it "Can construct and match llvm.getelementptr" $ do
      let ptrTy = LLVM.Pointer 0
          i32 = IntegerType Signless 32
          i64 = IntegerType Signless 64
          structTy = LLVM.LiteralStruct [i32, Float32Type]
          m = runIdentity $ buildModule $
                buildSimpleFunction "gep_test" [ptrTy] NoAttrs do
                  base <- blockArgument ptrTy
                  idx <- blockArgument i64
                  p0 <- LLVM.getelementptr ptrTy structTy base [LLVM.GEPDynamic idx, LLVM.GEPConst 1]
                  p1 <- LLVM.getelementptr ptrTy Float32Type p0 [LLVM.GEPConst 3]
                  Func.return [p1]
      MLIR.withContext \ctx -> do
        MLIR.registerAllDialects ctx
        nativeOp <- fromAST ctx (mempty, mempty) m
        MLIR.verifyOperation nativeOp >>= (`shouldBe` True)
        str <- MLIR.showOperation nativeOp
        str `shouldSatisfy` BS.isInfixOf "llvm.getelementptr %arg0[%arg1, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(i32, f32)>"
        str `shouldSatisfy` BS.isInfixOf "llvm.getelementptr %0[3] : (!llvm.ptr) -> !llvm.ptr, f32"
      let gepOp :: Operation
          gepOp = LLVM.GetElementPtr UnknownLocation ptrTy structTy "base"
                    [LLVM.GEPDynamic "idx", LLVM.GEPConst 1]
      case gepOp of
        LLVM.GetElementPtr UnknownLocation resTy elemTy base idxs -> do
          (resTy == ptrTy) `shouldBe` True
          (elemTy == structTy) `shouldBe` True
          base `shouldBe` "base"
          idxs `shouldBe` [LLVM.GEPDynamic "idx", LLVM.GEPConst 1]
        _ -> expectationFailure "LLVM.GetElementPtr failed to match"
      evaluate (length (opOperands (LLVM.GetElementPtr UnknownLocation ptrTy Float32Type "base" [LLVM.GEPConst minBound] :: Operation)))
        `shouldThrow` anyErrorCall

  it "location propagation in builder" $ do
      let f32 = Float32Type
      let m = runIdentity $ buildModule $ do
                buildSimpleFunction "f_loc" [f32] NoAttrs do
                  x <- blockArgument f32
                  y <- Arith.addf x x
                  setDefaultLocation (FileLocation "file.mlir" 4 10)
                  z <- Arith.addf y y
                  Func.return [z]
      MLIR.withContext \ctx -> do
        MLIR.registerAllDialects ctx
        nativeOp <- fromAST ctx (mempty, mempty) m
        MLIR.verifyOperation nativeOp >>= (`shouldBe` True)
        MLIR.showOperationWithLocation nativeOp >>= (`shouldBe` BS.intercalate "\n" [
            "#loc = loc(unknown)"
          , "module {"
          , "  func.func @f_loc(%arg0: f32 loc(unknown)) -> f32 {"
          , "    %0 = arith.addf %arg0, %arg0 : f32 loc(#loc)"
          , "    %1 = arith.addf %0, %0 : f32 loc(#loc1)"
          , "    return %1 : f32 loc(#loc1)"
          , "  } loc(#loc)"
          , "} loc(#loc)"
          , "#loc1 = loc(\"file.mlir\":4:10)"
          , ""])


main :: IO ()
main = hspec spec
