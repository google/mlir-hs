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

{-# LANGUAGE DeriveFunctor #-}
module MLIR.AST.Dialect.LLVM (
  -- * Types
    Type(..)
  , pattern Array
  , pattern Void
  , pattern LiteralStruct
  , pattern Pointer
  -- * Operations
  , GEPIndex(..)
  , pattern GetElementPtr
  , getelementptr
  , module MLIR.AST.Dialect.Generated.LLVM
  ) where

import MLIR.AST.Dialect.Generated.LLVM

import Data.Int (Int32)
import qualified Data.Array.IArray as IArray
import qualified Data.Map.Strict as M
import Data.Typeable
import Control.Monad.IO.Class
import Control.Monad.Trans.Cont
import qualified Language.C.Inline as C

import qualified MLIR.AST           as AST
import qualified MLIR.AST.Builder   as AST
import qualified MLIR.AST.IStorableArray as AST
import qualified MLIR.AST.Serialize as AST
import qualified MLIR.Native        as Native
import qualified MLIR.Native.FFI    as Native

C.context $ C.baseCtx <> Native.mlirCtx
C.include "mlir-c/Dialect/LLVM.h"

data Type = ArrayType Int AST.Type
          | VoidType
          | LiteralStructType [AST.Type]
          | PointerType Int
          -- TODO(apaszke): Structures, functions, vectors, etc.
          deriving Eq

instance AST.FromAST Type Native.Type where
  fromAST ctx env ty = case ty of
    ArrayType size t -> do
      nt <- AST.fromAST ctx env t
      let nsize = fromIntegral size
      [C.exp| MlirType { mlirLLVMArrayTypeGet($(MlirType nt), $(unsigned int nsize)) } |]
    VoidType -> [C.exp| MlirType { mlirLLVMVoidTypeGet($(MlirContext ctx)) } |]
    LiteralStructType fields -> evalContT $ do
      (numFields, nativeFields) <- AST.packFromAST ctx env fields
      liftIO $ [C.exp| MlirType {
        mlirLLVMStructTypeLiteralGet($(MlirContext ctx), $(intptr_t numFields),
                                     $(MlirType* nativeFields), false)
      } |]
    PointerType addrSpace -> do
      let nativeAddrSpace = fromIntegral addrSpace
      [C.exp| MlirType {
        mlirLLVMPointerTypeGet($(MlirContext ctx), $(unsigned int nativeAddrSpace))
      } |]


castLLVMType :: AST.Type -> Maybe Type
castLLVMType ty = case ty of
  AST.DialectType dty -> cast dty
  _                   -> Nothing

pattern Array :: Int -> AST.Type -> AST.Type
pattern Array n t <- (castLLVMType -> Just (ArrayType n t))
  where Array n t = AST.DialectType (ArrayType n t)

pattern Void :: AST.Type
pattern Void <- (castLLVMType -> Just VoidType)
  where Void = AST.DialectType VoidType

pattern LiteralStruct :: [AST.Type] -> AST.Type
pattern LiteralStruct fields <- (castLLVMType -> Just (LiteralStructType fields))
  where LiteralStruct fields = AST.DialectType (LiteralStructType fields)

-- | An opaque LLVM pointer type in the given address space (0 for default).
pattern Pointer :: Int -> AST.Type
pattern Pointer addrSpace <- (castLLVMType -> Just (PointerType addrSpace))
  where Pointer addrSpace = AST.DialectType (PointerType addrSpace)

--------------------------------------------------------------------------------
-- Hand-written operations

-- | Sentinel value used by MLIR's @llvm.getelementptr@ to mark dynamic indices
-- in @rawConstantIndices@ (@LLVM::GEPOp::kDynamicIndex@).
gepDynamicIndex :: Int32
gepDynamicIndex = minBound

-- | An index for @llvm.getelementptr@: either a constant 32-bit integer or a
-- dynamic SSA operand.
data GEPIndex operand
  = GEPConst Int32
  | GEPDynamic operand
  deriving (Eq, Show, Functor)

encodeGEPIndices :: [GEPIndex operand] -> ([Int32], [operand])
encodeGEPIndices = foldr step ([], [])
  where
    step (GEPConst c) (cs, ds)
      | c == gepDynamicIndex =
          error "LLVM.GetElementPtr: GEPConst cannot use minBound (reserved for dynamic indices)"
      | otherwise = (c : cs, ds)
    step (GEPDynamic v) (cs, ds) = (gepDynamicIndex : cs, v : ds)

decodeGEPIndices :: [Int32] -> [operand] -> Maybe [GEPIndex operand]
decodeGEPIndices [] [] = Just []
decodeGEPIndices (c:cs) ds
  | c == gepDynamicIndex = case ds of
      (d:ds') -> (GEPDynamic d :) <$> decodeGEPIndices cs ds'
      []      -> Nothing
  | otherwise = (GEPConst c :) <$> decodeGEPIndices cs ds
decodeGEPIndices [] (_:_) = Nothing

matchGEPOp :: AST.AbstractOperation operand
           -> Maybe (AST.Location, AST.Type, AST.Type, operand, [GEPIndex operand])
matchGEPOp AST.Operation
  { AST.opName = "llvm.getelementptr"
  , AST.opLocation = loc
  , AST.opResultTypes = AST.Explicit [resTy]
  , AST.opOperands = base : dynOperands
  , AST.opRegions = []
  , AST.opSuccessors = []
  , AST.opAttributes = attrs
  } = do
    AST.TypeAttr elemTy <- M.lookup "elem_type" attrs
    AST.DenseArrayAttr (AST.DenseInt32 rawArr) <- M.lookup "rawConstantIndices" attrs
    indices <- decodeGEPIndices (IArray.elems rawArr) dynOperands
    pure (loc, resTy, elemTy, base, indices)
matchGEPOp _ = Nothing

-- | Bidirectional pattern for @llvm.getelementptr@.
pattern GetElementPtr :: AST.Location -> AST.Type -> AST.Type
                      -> operand -> [GEPIndex operand]
                      -> AST.AbstractOperation operand
pattern GetElementPtr loc resTy elemTy base indices <- (matchGEPOp -> Just (loc, resTy, elemTy, base, indices))
  where
    GetElementPtr loc resTy elemTy base indices =
      let (rawConstants, dynOperands) = encodeGEPIndices indices
          rawArr :: AST.IStorableArray Int Int32
          rawArr = IArray.listArray (0, length rawConstants - 1) rawConstants
      in AST.Operation
        { AST.opName = "llvm.getelementptr"
        , AST.opLocation = loc
        , AST.opResultTypes = AST.Explicit [resTy]
        , AST.opOperands = base : dynOperands
        , AST.opRegions = []
        , AST.opSuccessors = []
        , AST.opAttributes = M.fromList
            [ ("elem_type", AST.TypeAttr elemTy)
            , ("rawConstantIndices", AST.DenseArrayAttr (AST.DenseInt32 rawArr))
            ]
        }

-- | A builder for @llvm.getelementptr@.
getelementptr :: AST.MonadBlockBuilder m
              => AST.Type              -- ^ Result pointer type.
              -> AST.Type              -- ^ Base element type (@elem_type@).
              -> AST.Value             -- ^ Base pointer operand.
              -> [GEPIndex AST.Value]  -- ^ Constant and dynamic indices.
              -> m AST.Value
getelementptr resTy elemTy base indices = do
  res <- AST.emitOp $ GetElementPtr AST.UnknownLocation resTy elemTy
           (AST.operand base) (fmap (fmap AST.operand) indices)
  case res of
    [v] -> pure v
    _   -> error "LLVM.getelementptr: expected single result"
