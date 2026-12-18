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

-- | Shared helpers for tests that exercise the native bindings.
module MLIR.Test.Native (
    prepareContext,
    withModule,
    findOperation,
    collectOperationNames,
    shouldContainBS,
    shouldNotContainBS,
  ) where

import Test.Hspec

import qualified Data.ByteString as BS
import Data.IORef
import Data.Maybe (fromMaybe)

import qualified MLIR.Native as MLIR
import qualified MLIR.Native.Pass as MLIR

-- | Create a context with all dialects loaded and all passes registered.
prepareContext :: IO MLIR.Context
prepareContext = do
  ctx <- MLIR.createContext
  MLIR.registerAllDialects ctx
  MLIR.registerAllPasses
  return ctx

-- | Parse a module, failing the test if it does not parse.
withModule :: MLIR.Context -> BS.ByteString -> (MLIR.Module -> IO a) -> IO a
withModule ctx src f = MLIR.withStringRef src \ref ->
  MLIR.withParsedModule ctx ref \case
    Just m -> f m
    Nothing -> error "failed to parse test module"

-- | Find the first operation (in pre-order) with the given name.
findOperation :: MLIR.Operation -> BS.ByteString -> IO MLIR.Operation
findOperation root name = do
  found <- newIORef Nothing
  MLIR.walkOperation root MLIR.PreOrder \op -> do
    opName <- MLIR.getOperationNameString op
    if opName == name
      then writeIORef found (Just op) >> return MLIR.Interrupt
      else return MLIR.Advance
  fromMaybe (error $ "no operation named " <> show name) <$> readIORef found

-- | Names of all operations nested in (and including) the root.
collectOperationNames :: MLIR.WalkOrder -> MLIR.Operation -> IO [BS.ByteString]
collectOperationNames order root = do
  names <- newIORef []
  MLIR.walkOperation root order \op -> do
    MLIR.getOperationNameString op >>= \n -> modifyIORef names (n:)
    return MLIR.Advance
  reverse <$> readIORef names

shouldContainBS :: BS.ByteString -> BS.ByteString -> Expectation
shouldContainBS str sub = str `shouldSatisfy` BS.isInfixOf sub

shouldNotContainBS :: BS.ByteString -> BS.ByteString -> Expectation
shouldNotContainBS str sub = str `shouldNotSatisfy` BS.isInfixOf sub
