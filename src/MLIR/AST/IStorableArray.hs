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

module MLIR.AST.IStorableArray (IStorableArray, unsafeWithIStorableArray) where

import Data.Ix
import Data.Array.Storable
import Data.Array.Base
import Foreign.Ptr
import Foreign.Storable
import System.IO.Unsafe

newtype IStorableArray i e = UnsafeIStorableArray (StorableArray i e)

unsafeWithIStorableArray :: IStorableArray i e -> (Ptr e -> IO c) -> IO c
unsafeWithIStorableArray (UnsafeIStorableArray arr) = withStorableArray arr

instance Storable e => IArray IStorableArray e where
  bounds (UnsafeIStorableArray arr) = unsafeDupablePerformIO $ getBounds arr
  numElements = rangeSize . bounds
  unsafeArray bs inits = unsafeDupablePerformIO $ do
    arr <- newArray_ bs
    mapM_ (uncurry $ unsafeWrite arr) inits
    return $ UnsafeIStorableArray arr
  unsafeAt (UnsafeIStorableArray arr) i = unsafeDupablePerformIO $ unsafeRead arr i

instance (Ix i, Show i, Show e, Storable e) => Show (IStorableArray i e) where
  showsPrec = showsIArray

instance (Ix i, Eq e, Storable e) => Eq (IStorableArray i e) where
  a == b = (bounds a == bounds b) &&
    (all id [unsafeAt a i == unsafeAt b i | i <- [0 .. numElements a - 1]])
