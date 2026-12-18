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

{-|
This module defines a set of Haskell types wrapping references to native C++
MLIR objects along with some basic operations on them. See the submodules for
more specialized components such as an 'MLIR.Native.ExecutionEngine.ExecutionEngine'
or 'MLIR.Native.Pass.PassManager'.
-}
module MLIR.Native (
    -- * Contexts
    Context,
    createContext,
    destroyContext,
    withContext,
    HasContext(..),
    enableMultithreading,
    -- ** Dialect registration
    registerAllDialects,
    getNumLoadedDialects,
    -- * Type
    Type,
    parseType,
    showType,
    -- * Attribute
    Attribute,
    parseAttribute,
    showAttribute,
    -- * Location
    Location,
    getFileLineColLocation,
    getNameLocation,
    getUnknownLocation,
    showLocation,
    -- * Operation
    Operation,
    getOperationName,
    getOperationNameString,
    getOperationLocation,
    showOperation,
    showOperationWithLocation,
    verifyOperation,
    -- ** Structure
    getParentOperation,
    getOperationBlock,
    getOperationOperands,
    getOperationResults,
    -- ** Mutation
    setOperationOperand,
    getOperationAttribute,
    setOperationAttribute,
    removeOperationAttribute,
    cloneOperation,
    destroyOperation,
    removeOperationFromParent,
    moveOperationBefore,
    moveOperationAfter,
    -- ** Walking
    WalkOrder(..),
    WalkResult(..),
    walkOperation,
    -- * Value
    Value,
    getValueType,
    showValue,
    replaceAllUsesOfWith,
    -- * Region
    Region,
    getOperationRegions,
    getRegionBlocks,
    -- * Block
    Block,
    showBlock,
    getBlockOperations,
    getBlockArguments,
    -- * Module
    Module,
    createEmptyModule,
    parseModule,
    destroyModule,
    withEmptyModule,
    withParsedModule,
    getModuleBody,
    moduleAsOperation,
    moduleFromOperation,
    showModule,
    -- * StringRef
    StringRef(..),
    withStringRef,
    peekStringRef,
    -- * Identifier
    Identifier,
    createIdentifier,
    identifierString,
    -- * LogicalResult
    LogicalResult,
    pattern Failure,
    pattern Success,
    -- * Debugging utilities
    setDebugMode,
    HasDump(..),
  ) where

import qualified Data.ByteString as BS

import Foreign.Ptr
import Foreign.Storable
import Foreign.Marshal.Alloc
import Foreign.Marshal.Utils (fromBool)
import qualified Language.C.Inline as C

import Control.Monad
import Control.Monad.IO.Class
import Control.Monad.Trans.Cont
import Control.Exception (bracket)

import MLIR.Native.FFI
import MLIR.Native.Callback

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/Support.h"
C.include "mlir-c/Debug.h"
C.include "mlir-c/IR.h"
C.include "mlir-c/Pass.h"
C.include "mlir-c/Conversion.h"
C.include "mlir-c/RegisterEverything.h"

C.verbatim stringCallbackDecl
C.verbatim callbackDecls

-- TODO(apaszke): Flesh this out based on the header

--------------------------------------------------------------------------------
-- Context management

-- | Creates a native MLIR context.
createContext :: IO Context
createContext = [C.exp| MlirContext { mlirContextCreate() } |]

-- | Destroys a native MLIR context.
destroyContext :: Context -> IO ()
destroyContext ctx = [C.exp| void { mlirContextDestroy($(MlirContext ctx)) } |]

-- | Wraps an IO action that gets access to a fresh MLIR context.
withContext :: (Context -> IO a) -> IO a
withContext = bracket createContext destroyContext

-- TODO(apaszke): Can this be pure?
-- | A typeclass for retrieving MLIR contexts managing other native types.
class HasContext a where
  -- | Retrieve the MLIR context that manages the storage of the native value.
  getContext :: a -> IO Context

--------------------------------------------------------------------------------
-- Dialect registration

-- | Register all builtin MLIR dialects in the specified 'Context'.
registerAllDialects :: Context -> IO ()
registerAllDialects ctx = [C.block| void {
    MlirDialectRegistry registry = mlirDialectRegistryCreate();
    mlirRegisterAllDialects(registry);
    mlirContextAppendDialectRegistry($(MlirContext ctx), registry);
    mlirDialectRegistryDestroy(registry);
    mlirContextLoadAllAvailableDialects($(MlirContext ctx));
  } |]

-- | Retrieve the count of dialects currently registered in the 'Context'.
getNumLoadedDialects :: Context -> IO Int
getNumLoadedDialects ctx = fromIntegral <$>
  [C.exp| intptr_t { mlirContextGetNumLoadedDialects($(MlirContext ctx)) } |]

-- | Enable or disable multithreading in the 'Context'.
--
-- Multithreaded pass pipelines may invoke Haskell callbacks (for example
-- external passes) from threads not created by the Haskell runtime. This is
-- only supported when the program is linked with the threaded runtime
-- (@-threaded@); otherwise disable multithreading before running them.
enableMultithreading :: Context -> Bool -> IO ()
enableMultithreading ctx enable = do
  let nativeEnable = fromBool enable
  [C.exp| void {
    mlirContextEnableMultithreading($(MlirContext ctx), $(bool nativeEnable))
  } |]

--------------------------------------------------------------------------------
-- Types and attributes

-- | Parse a type from its textual form. Returns 'Nothing' on failure.
parseType :: Context -> BS.ByteString -> IO (Maybe Type)
parseType ctx str = withStringRef str \(StringRef ptr len) -> nullable <$>
  [C.exp| MlirType {
    mlirTypeParseGet($(MlirContext ctx), (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Show the type using the MLIR printer.
showType :: Type -> IO BS.ByteString
showType ty = showSomething \ctx -> [C.exp| void {
    mlirTypePrint($(MlirType ty), HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | Parse an attribute from its textual form. Returns 'Nothing' on failure.
parseAttribute :: Context -> BS.ByteString -> IO (Maybe Attribute)
parseAttribute ctx str = withStringRef str \(StringRef ptr len) -> nullable <$>
  [C.exp| MlirAttribute {
    mlirAttributeParseGet($(MlirContext ctx), (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Show the attribute using the MLIR printer.
showAttribute :: Attribute -> IO BS.ByteString
showAttribute attr = showSomething \ctx -> [C.exp| void {
    mlirAttributePrint($(MlirAttribute attr), HaskellMlirStringCallback, $(void* ctx))
  } |]

--------------------------------------------------------------------------------
-- Locations

-- | Create an unknown source location.
getUnknownLocation :: Context -> IO Location
getUnknownLocation ctx =
  [C.exp| MlirLocation { mlirLocationUnknownGet($(MlirContext ctx)) } |]

getFileLineColLocation :: Context -> StringRef -> C.CUInt -> C.CUInt -> IO Location
getFileLineColLocation ctx (StringRef sPtr len) line col  =
  [C.exp| MlirLocation {
    mlirLocationFileLineColGet(
      $(MlirContext ctx),
      (MlirStringRef){$(char* sPtr), $(size_t len)},
      $(unsigned int line),
      $(unsigned int col)) } |]

getNameLocation :: Context -> StringRef -> Location -> IO Location
getNameLocation ctx (StringRef sPtr len) childLoc =
  [C.exp| MlirLocation {
    mlirLocationNameGet(
      $(MlirContext ctx),
      (MlirStringRef){$(char* sPtr), $(size_t len)},
      $(MlirLocation childLoc)) } |]

-- TODO(apaszke): No destructor for locations?

-- | Show the location using the MLIR printer.
showLocation :: Location -> IO BS.ByteString
showLocation loc = showSomething \ctx -> [C.exp| void {
    mlirLocationPrint($(MlirLocation loc), HaskellMlirStringCallback, $(void* ctx))
  } |]

--------------------------------------------------------------------------------
-- Operation

instance HasContext Operation where
  getContext op = [C.exp| MlirContext { mlirOperationGetContext($(MlirOperation op)) } |]

-- | Retrieve the name of the given operation.
getOperationName :: Operation -> IO Identifier
getOperationName op =
  [C.exp| MlirIdentifier { mlirOperationGetName($(MlirOperation op)) } |]

-- | Retrieve the name of the given operation as a 'BS.ByteString'.
getOperationNameString :: Operation -> IO BS.ByteString
getOperationNameString = getOperationName >=> identifierString >=> peekStringRef

-- | Retrieve the location of the given operation.
getOperationLocation :: Operation -> IO Location
getOperationLocation op =
  [C.exp| MlirLocation { mlirOperationGetLocation($(MlirOperation op)) } |]

-- | Show the operation using the MLIR printer.
showOperation :: Operation -> IO BS.ByteString
showOperation op = showSomething \ctx ->
  [C.block| void {
    MlirOpPrintingFlags flags = mlirOpPrintingFlagsCreate();
    mlirOperationPrintWithFlags($(MlirOperation op), flags,
                                HaskellMlirStringCallback, $(void* ctx));
    mlirOpPrintingFlagsDestroy(flags);
  } |]

-- TODO(jpienaar): This should probably be more general options supported.
-- | Show the operation with location using the MLIR printer.
showOperationWithLocation :: Operation -> IO BS.ByteString
showOperationWithLocation op = showSomething \ctx ->
  [C.block| void {
    MlirOpPrintingFlags flags = mlirOpPrintingFlagsCreate();
    mlirOpPrintingFlagsEnableDebugInfo(flags, /*enable=*/true, /*prettyForm=*/false);
    mlirOperationPrintWithFlags($(MlirOperation op), flags,
                                HaskellMlirStringCallback, $(void* ctx));
    mlirOpPrintingFlagsDestroy(flags);
  } |]

-- | Check validity of the operation.
verifyOperation :: Operation -> IO Bool
verifyOperation op =
  (1==) <$> [C.exp| bool { mlirOperationVerify($(MlirOperation op)) } |]

-- | Returns the operation immediately enclosing the given one, if any.
getParentOperation :: Operation -> IO (Maybe Operation)
getParentOperation op = nullable <$>
  [C.exp| MlirOperation { mlirOperationGetParentOperation($(MlirOperation op)) } |]

-- | Returns the block containing the operation, if any.
getOperationBlock :: Operation -> IO (Maybe Block)
getOperationBlock op = nullable <$>
  [C.exp| MlirBlock { mlirOperationGetBlock($(MlirOperation op)) } |]

-- | Returns the operands of the operation.
getOperationOperands :: Operation -> IO [Value]
getOperationOperands op = do
  n <- [C.exp| intptr_t { mlirOperationGetNumOperands($(MlirOperation op)) } |]
  forM [0 .. n - 1] \i ->
    [C.exp| MlirValue { mlirOperationGetOperand($(MlirOperation op), $(intptr_t i)) } |]

-- | Returns the results of the operation.
getOperationResults :: Operation -> IO [Value]
getOperationResults op = do
  n <- [C.exp| intptr_t { mlirOperationGetNumResults($(MlirOperation op)) } |]
  forM [0 .. n - 1] \i ->
    [C.exp| MlirValue { mlirOperationGetResult($(MlirOperation op), $(intptr_t i)) } |]

-- | Replace the operand at the given position.
setOperationOperand :: Operation -> Int -> Value -> IO ()
setOperationOperand op pos value = do
  numOperands <- [C.exp| intptr_t { mlirOperationGetNumOperands($(MlirOperation op)) } |]
  let nativePos = fromIntegral pos
  when (pos < 0 || nativePos >= numOperands) $
    error $ "setOperationOperand: index " <> show pos <> " out of bounds (numOperands=" <> show numOperands <> ")"
  [C.exp| void {
    mlirOperationSetOperand($(MlirOperation op), $(intptr_t nativePos), $(MlirValue value))
  } |]

-- | Look up an attribute (inherent or discardable) by name.
getOperationAttribute :: Operation -> BS.ByteString -> IO (Maybe Attribute)
getOperationAttribute op name = withStringRef name \(StringRef ptr len) -> nullable <$>
  [C.exp| MlirAttribute {
    mlirOperationGetAttributeByName($(MlirOperation op),
                                    (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Set an attribute by name, replacing any existing value.
setOperationAttribute :: Operation -> BS.ByteString -> Attribute -> IO ()
setOperationAttribute op name attr = withStringRef name \(StringRef ptr len) ->
  [C.exp| void {
    mlirOperationSetAttributeByName($(MlirOperation op),
                                    (MlirStringRef){$(char* ptr), $(size_t len)},
                                    $(MlirAttribute attr))
  } |]

-- | Remove an attribute by name. Returns 'False' if it was not present.
removeOperationAttribute :: Operation -> BS.ByteString -> IO Bool
removeOperationAttribute op name = withStringRef name \(StringRef ptr len) -> (/= 0) <$>
  [C.exp| bool {
    mlirOperationRemoveAttributeByName($(MlirOperation op),
                                       (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Create a deep copy of the operation. The copy is not inserted anywhere
-- and is owned by the caller.
cloneOperation :: Operation -> IO Operation
cloneOperation op =
  [C.exp| MlirOperation { mlirOperationClone($(MlirOperation op)) } |]

-- | Destroy an operation that is not owned by a block.
destroyOperation :: Operation -> IO ()
destroyOperation op = [C.exp| void { mlirOperationDestroy($(MlirOperation op)) } |]

-- | Detach the operation from its block. The caller becomes its owner.
removeOperationFromParent :: Operation -> IO ()
removeOperationFromParent op =
  [C.exp| void { mlirOperationRemoveFromParent($(MlirOperation op)) } |]

-- | @moveOperationBefore op other@ moves @op@ right before @other@, possibly
-- into a different block.
moveOperationBefore :: Operation -> Operation -> IO ()
moveOperationBefore op other =
  [C.exp| void { mlirOperationMoveBefore($(MlirOperation op), $(MlirOperation other)) } |]

-- | @moveOperationAfter op other@ moves @op@ right after @other@, possibly
-- into a different block.
moveOperationAfter :: Operation -> Operation -> IO ()
moveOperationAfter op other =
  [C.exp| void { mlirOperationMoveAfter($(MlirOperation op), $(MlirOperation other)) } |]

--------------------------------------------------------------------------------
-- Walking

-- | The order in which 'walkOperation' visits nested operations.
data WalkOrder = PreOrder | PostOrder
                 deriving (Eq, Show)

-- | Controls how 'walkOperation' proceeds after visiting an operation.
data WalkResult
  = Advance    -- ^ Continue the walk.
  | Interrupt  -- ^ Stop the walk.
  | Skip       -- ^ Do not visit the regions of this operation (pre-order only).
  deriving (Eq, Show)

-- | Visit the operation and all operations nested within it. Exceptions
-- thrown by the callback interrupt the walk and are rethrown afterwards.
walkOperation :: Operation -> WalkOrder -> (Operation -> IO WalkResult) -> IO ()
walkOperation op order f = do
  slot <- newErrorSlot
  let nativeOrder = case order of PreOrder -> 0; PostOrder -> 1
      toNative = \case Advance -> 0; Interrupt -> 1; Skip -> 2
      callback :: Callback1
      callback p = guarded slot 1 $ toNative <$> f (OperationPtr $ castPtr p)
  propagatingErrors [slot] $ withUserData callback \userData ->
    [C.exp| void {
      mlirOperationWalk($(MlirOperation op), HaskellMlirWalkCallback,
                        $(void* userData), (MlirWalkOrder)$(int nativeOrder))
    } |]

--------------------------------------------------------------------------------
-- Region

-- | Returns the first Region in a Operation.
getOperationFirstRegion :: Operation -> IO (Maybe Region)
getOperationFirstRegion op = nullable <$> [C.exp| MlirRegion {
    mlirOperationGetFirstRegion($(MlirOperation op))
  } |]

-- | Returns the next Region in an Operation.
getOperationNextRegion :: Region -> IO (Maybe Region)
getOperationNextRegion region = nullable <$> [C.exp| MlirRegion {
    mlirRegionGetNextInOperation($(MlirRegion region))
  } |]

-- | Returns the regions of an Operation.
getOperationRegions :: Operation -> IO [Region]
getOperationRegions op = unrollIOMaybe getOperationNextRegion (getOperationFirstRegion op)

-- | Returns the first Block in a Region.
getRegionFirstBlock :: Region -> IO (Maybe Block)
getRegionFirstBlock region = nullable <$> [C.exp| MlirBlock {
    mlirRegionGetFirstBlock($(MlirRegion region))
  } |]

-- | Returns the next Block in a Region.
getRegionNextBlock :: Block -> IO (Maybe Block)
getRegionNextBlock block = nullable <$> [C.exp| MlirBlock {
    mlirBlockGetNextInRegion($(MlirBlock block))
  } |]

-- | Returns the Blocks in a Region.
getRegionBlocks :: Region -> IO [Block]
getRegionBlocks region = unrollIOMaybe getRegionNextBlock (getRegionFirstBlock region)

--------------------------------------------------------------------------------
-- Block

-- | Show the block using the MLIR printer.
showBlock :: Block -> IO BS.ByteString
showBlock block = showSomething \ctx -> [C.exp| void {
    mlirBlockPrint($(MlirBlock block), HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | Returns the first operation in a block.
getFirstOperationBlock :: Block -> IO (Maybe Operation)
getFirstOperationBlock block = nullable <$>
  [C.exp| MlirOperation { mlirBlockGetFirstOperation($(MlirBlock block)) } |]

-- | Returns the next operation in the block. Returns 'Nothing' if last
-- operation in block.
getNextOperationBlock :: Operation -> IO (Maybe Operation)
getNextOperationBlock childOp = nullable <$> [C.exp| MlirOperation {
  mlirOperationGetNextInBlock($(MlirOperation childOp)) } |]

-- | Returns the Operations in a Block.
getBlockOperations :: Block -> IO [Operation]
getBlockOperations block = unrollIOMaybe getNextOperationBlock (getFirstOperationBlock block)

-- | Returns the arguments of a block.
getBlockArguments :: Block -> IO [Value]
getBlockArguments block = do
  n <- [C.exp| intptr_t { mlirBlockGetNumArguments($(MlirBlock block)) } |]
  forM [0 .. n - 1] \i ->
    [C.exp| MlirValue { mlirBlockGetArgument($(MlirBlock block), $(intptr_t i)) } |]

--------------------------------------------------------------------------------
-- Value

-- | Returns the type of the value.
getValueType :: Value -> IO Type
getValueType value = [C.exp| MlirType { mlirValueGetType($(MlirValue value)) } |]

-- | Show the value using the MLIR printer.
showValue :: Value -> IO BS.ByteString
showValue value = showSomething \ctx -> [C.exp| void {
    mlirValuePrint($(MlirValue value), HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | @replaceAllUsesOfWith of with@ makes every user of @of@ use @with@ instead.
replaceAllUsesOfWith :: Value -> Value -> IO ()
replaceAllUsesOfWith of_ with =
  [C.exp| void { mlirValueReplaceAllUsesOfWith($(MlirValue of_), $(MlirValue with)) } |]

--------------------------------------------------------------------------------
-- Module

instance HasContext Module where
  getContext m = [C.exp| MlirContext { mlirModuleGetContext($(MlirModule m)) } |]

-- | Create an empty module.
createEmptyModule :: Location -> IO Module
createEmptyModule loc =
  [C.exp| MlirModule { mlirModuleCreateEmpty($(MlirLocation loc)) } |]

-- | Parse a module from a string. Returns 'Nothing' in case of parse failure.
parseModule :: Context -> StringRef -> IO (Maybe Module)
parseModule ctx (StringRef sPtr len) = nullable <$>
  [C.exp| MlirModule {
    mlirModuleCreateParse($(MlirContext ctx),
                          (MlirStringRef){$(char* sPtr), $(size_t len)})
  } |]

-- | Destroy all resources associated with a 'Module'.
destroyModule :: Module -> IO ()
destroyModule m =
  [C.exp| void { mlirModuleDestroy($(MlirModule m)) } |]

-- | Run an IO action with a freshly created empty 'Module', destroying it afterwards.
withEmptyModule :: Location -> (Module -> IO a) -> IO a
withEmptyModule loc = bracket (createEmptyModule loc) destroyModule

-- | Parse a 'Module' from a string and destroy it after the action completes.
withParsedModule :: Context -> StringRef -> (Maybe Module -> IO a) -> IO a
withParsedModule ctx str =
  bracket (parseModule ctx str)
          (\case Just m  -> destroyModule m
                 Nothing -> return ())

-- | Retrieve the block containing all module definitions.
getModuleBody :: Module -> IO Block
getModuleBody m = [C.exp| MlirBlock { mlirModuleGetBody($(MlirModule m)) } |]

-- TODO(apaszke): Can this be pure?
-- | Convert a module to an 'Operation'.
moduleAsOperation :: Module -> IO Operation
moduleAsOperation m =
  [C.exp| MlirOperation { mlirModuleGetOperation($(MlirModule m)) } |]

-- | Inverse of 'moduleAsOperation'. Returns 'Nothing' if the operation is not a
-- builtin MLIR module operation.
moduleFromOperation :: Operation -> IO (Maybe Module)
moduleFromOperation op =
  nullable <$> [C.exp| MlirModule { mlirModuleFromOperation($(MlirOperation op)) } |]

-- | Show the module using the MLIR printer.
showModule :: Module -> IO BS.ByteString
showModule = moduleAsOperation >=> showOperation

--------------------------------------------------------------------------------
-- StringRef

data StringRef = StringRef (Ptr C.CChar) C.CSize

-- MLIR sometimes expects null-terminated StringRefs, so we can't use
-- unsafeUseAsCStringLen, because ByteStrings are not guaranteed to have a terminator
-- | Use a 'BS.ByteString' as a 'StringRef'. This is O(n) due to MLIR sometimes
-- requiring the 'StringRef's to be null-terminated.
withStringRef :: BS.ByteString -> (StringRef -> IO a) -> IO a
withStringRef s f = BS.useAsCString s \ptr -> f $ StringRef ptr $ fromIntegral $ BS.length s

-- | Copy a 'StringRef' as a 'BS.ByteString'. This is an O(n) operation.
peekStringRef :: StringRef -> IO BS.ByteString
peekStringRef (StringRef ref size) = BS.packCStringLen (ref, fromIntegral size)

--------------------------------------------------------------------------------
-- Identifier

-- | View an identifier as a 'StringRef'. The result is valid for as long as the
-- 'Context' managing the identifier.
identifierString :: Identifier -> IO StringRef
identifierString ident = evalContT $ do
  namePtrPtr <- ContT alloca
  sizePtr    <- ContT alloca
  liftIO $ do
    [C.block| void {
      MlirStringRef identStr = mlirIdentifierStr($(MlirIdentifier ident));
      *$(const char** namePtrPtr) = identStr.data;
      *$(size_t* sizePtr) = identStr.length;
    } |]
    StringRef <$> peek namePtrPtr <*> peek sizePtr

-- | Create an identifier from a 'StringRef'.
createIdentifier :: Context -> StringRef -> IO Identifier
createIdentifier ctx (StringRef ref size) =
  [C.exp| MlirIdentifier {
    mlirIdentifierGet($(MlirContext ctx), (MlirStringRef){$(char* ref), $(size_t size)})
  } |]

--------------------------------------------------------------------------------
-- Utilities

-- | Unroll using a function that is equivalent to "get next" inside IO.
unrollIOMaybe :: (a -> IO (Maybe a)) -> IO (Maybe a) -> IO [a]
unrollIOMaybe fn = go []
  where
    go acc step = do
      x <- step
      case x of
        Nothing -> return (reverse acc)
        Just x' -> go (x' : acc) (fn x')

--------------------------------------------------------------------------------
-- Debugging utilities

-- | Enable or disable debug logging in MLIR.
setDebugMode :: Bool -> IO ()
setDebugMode enable = do
  let nativeEnable = if enable then 1 else 0
  [C.exp| void { mlirEnableGlobalDebug($(bool nativeEnable)) } |]


-- | A class for native objects that can be dumped to standard error output.
class HasDump a where
  -- | Display the value in the standard error output.
  dump :: a -> IO ()

instance HasDump Operation where
  dump op = [C.exp| void { mlirOperationDump($(MlirOperation op)) } |]

instance HasDump Module where
  dump = moduleAsOperation >=> dump
