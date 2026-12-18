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

module MLIR.Native.Pass (
    -- * Pass manager
    PassManager,
    OpPassManager,
    Pass,
    createPassManager,
    createPassManagerOnOperation,
    destroyPassManager,
    withPassManager,
    withPassManagerOnOperation,
    runPasses,
    addOwnedPass,
    -- * Nested pass managers and textual pipelines
    registerAllPasses,
    passManagerAsOpPassManager,
    getNestedPassManager,
    getNestedOpPassManager,
    addOwnedPassToOpPassManager,
    addPipeline,
    parsePipeline,
    showPipeline,
    -- * Instrumentation
    enableVerifier,
    enableTiming,
    PassDisplayMode(..),
    enableStatistics,
    IRPrintingConfig(..),
    defaultIRPrintingConfig,
    enableIRPrinting,
    -- * Conversion passes
    addConvertMemRefToLLVMPass,
    addConvertArithToLLVMPass,
    addConvertControlFlowToLLVMPass,
    addConvertFuncToLLVMPass,
    addConvertUBToLLVMPass,
    addConvertVectorToLLVMPass,
    addConvertReconcileUnrealizedCastsPass,
  ) where

import qualified Language.C.Inline as C
import qualified Data.ByteString as BS

import Control.Exception (bracket)
import Foreign.Marshal.Utils (fromBool)

import MLIR.Native (StringRef(..), withStringRef)
import MLIR.Native.FFI

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Pass.h"
C.include "mlir-c/Conversion.h"
C.include "mlir-c/RegisterEverything.h"

C.verbatim stringCallbackDecl

--------------------------------------------------------------------------------
-- Pass manager

createPassManager :: Context -> IO PassManager
createPassManager ctx =
  [C.exp| MlirPassManager { mlirPassManagerCreate($(MlirContext ctx)) } |]

-- | Create a pass manager anchored on operations with the given name (e.g.
-- @"builtin.module"@ or @"func.func"@).
createPassManagerOnOperation :: Context -> BS.ByteString -> IO PassManager
createPassManagerOnOperation ctx anchor = withStringRef anchor \(StringRef ptr len) ->
  [C.exp| MlirPassManager {
    mlirPassManagerCreateOnOperation($(MlirContext ctx),
                                     (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

destroyPassManager :: PassManager -> IO ()
destroyPassManager pm =
  [C.exp| void { mlirPassManagerDestroy($(MlirPassManager pm)) } |]

withPassManager :: Context -> (PassManager -> IO a) -> IO a
withPassManager ctx = bracket (createPassManager ctx) destroyPassManager

-- | Run an action with a pass manager anchored on operations with the given
-- name, destroying it afterwards.
withPassManagerOnOperation :: Context -> BS.ByteString -> (PassManager -> IO a) -> IO a
withPassManagerOnOperation ctx anchor =
  bracket (createPassManagerOnOperation ctx anchor) destroyPassManager

runPasses :: PassManager -> Operation -> IO LogicalResult
runPasses pm op =
  [C.exp| MlirLogicalResult { mlirPassManagerRunOnOp($(MlirPassManager pm), $(MlirOperation op)) } |]

-- | Add a pass to the top level of the pass manager, transferring ownership.
addOwnedPass :: PassManager -> Pass -> IO ()
addOwnedPass pm pass =
  [C.exp| void { mlirPassManagerAddOwnedPass($(MlirPassManager pm), $(MlirPass pass)) } |]

--------------------------------------------------------------------------------
-- Nested pass managers and textual pipelines

-- | Register all upstream MLIR passes in the global registry, so that they
-- can be referenced from textual pipelines. Safe to call more than once.
registerAllPasses :: IO ()
registerAllPasses = [C.exp| void { mlirRegisterAllPasses() } |]

-- | View the top level of a pass manager as an 'OpPassManager'.
passManagerAsOpPassManager :: PassManager -> IO OpPassManager
passManagerAsOpPassManager pm =
  [C.exp| MlirOpPassManager { mlirPassManagerGetAsOpPassManager($(MlirPassManager pm)) } |]

-- | Returns the pass manager nested under the top level for operations with
-- the given name, creating it if necessary.
getNestedPassManager :: PassManager -> BS.ByteString -> IO OpPassManager
getNestedPassManager pm name = withStringRef name \(StringRef ptr len) ->
  [C.exp| MlirOpPassManager {
    mlirPassManagerGetNestedUnder($(MlirPassManager pm),
                                  (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Like 'getNestedPassManager', but nests under an 'OpPassManager'.
getNestedOpPassManager :: OpPassManager -> BS.ByteString -> IO OpPassManager
getNestedOpPassManager opm name = withStringRef name \(StringRef ptr len) ->
  [C.exp| MlirOpPassManager {
    mlirOpPassManagerGetNestedUnder($(MlirOpPassManager opm),
                                    (MlirStringRef){$(char* ptr), $(size_t len)})
  } |]

-- | Add a pass to an 'OpPassManager', transferring ownership.
addOwnedPassToOpPassManager :: OpPassManager -> Pass -> IO ()
addOwnedPassToOpPassManager opm pass =
  [C.exp| void { mlirOpPassManagerAddOwnedPass($(MlirOpPassManager opm), $(MlirPass pass)) } |]

-- | Append the passes of a textual pipeline (e.g. @"canonicalize,cse"@ or
-- @"func.func(canonicalize)"@) to the pass manager. On failure, returns the
-- error message produced by the pipeline parser.
addPipeline :: OpPassManager -> BS.ByteString -> IO (Either BS.ByteString ())
addPipeline opm pipeline = withStringRef pipeline \(StringRef ptr len) ->
  toEither <$> captureString \ctx -> [C.exp| MlirLogicalResult {
    mlirOpPassManagerAddPipeline($(MlirOpPassManager opm),
                                 (MlirStringRef){$(char* ptr), $(size_t len)},
                                 HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | Parse a full textual pipeline anchored on the pass manager operation
-- (e.g. @"builtin.module(func.func(canonicalize,cse))"@) and add it to the
-- pass manager. On failure, returns the error message.
parsePipeline :: OpPassManager -> BS.ByteString -> IO (Either BS.ByteString ())
parsePipeline opm pipeline = withStringRef pipeline \(StringRef ptr len) ->
  toEither <$> captureString \ctx -> [C.exp| MlirLogicalResult {
    mlirParsePassPipeline($(MlirOpPassManager opm),
                          (MlirStringRef){$(char* ptr), $(size_t len)},
                          HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | Render the pipeline held by the pass manager in textual form.
showPipeline :: OpPassManager -> IO BS.ByteString
showPipeline opm = showSomething \ctx -> [C.exp| void {
    mlirPrintPassPipeline($(MlirOpPassManager opm), HaskellMlirStringCallback, $(void* ctx))
  } |]

toEither :: (LogicalResult, BS.ByteString) -> Either BS.ByteString ()
toEither (Success, _) = Right ()
toEither (Failure, err) = Left err

--------------------------------------------------------------------------------
-- Instrumentation

-- | Enable or disable verification of the IR after each pass (on by default).
enableVerifier :: PassManager -> Bool -> IO ()
enableVerifier pm enable = do
  let nativeEnable = fromBool enable
  [C.exp| void { mlirPassManagerEnableVerifier($(MlirPassManager pm), $(bool nativeEnable)) } |]

-- | Report pass timing to standard error when the pass manager is destroyed.
enableTiming :: PassManager -> IO ()
enableTiming pm = [C.exp| void { mlirPassManagerEnableTiming($(MlirPassManager pm)) } |]

-- | How pass statistics are displayed.
data PassDisplayMode = DisplayList | DisplayPipeline
                       deriving (Eq, Show)

-- | Report pass statistics to standard error when the pass manager is
-- destroyed.
enableStatistics :: PassManager -> PassDisplayMode -> IO ()
enableStatistics pm mode = do
  let nativeMode = case mode of DisplayList -> 0; DisplayPipeline -> 1
  [C.exp| void {
    mlirPassManagerEnableStatistics($(MlirPassManager pm),
                                    (MlirPassDisplayMode)$(int nativeMode))
  } |]

-- | Options for 'enableIRPrinting'.
data IRPrintingConfig = IRPrintingConfig
  { printBeforeAll          :: Bool
  , printAfterAll           :: Bool
  , printModuleScope        :: Bool
  , printAfterOnlyOnChange  :: Bool
  , printAfterOnlyOnFailure :: Bool
  } deriving (Eq, Show)

-- | Print the IR after every pass, without module scope.
defaultIRPrintingConfig :: IRPrintingConfig
defaultIRPrintingConfig = IRPrintingConfig
  { printBeforeAll = False
  , printAfterAll = True
  , printModuleScope = False
  , printAfterOnlyOnChange = False
  , printAfterOnlyOnFailure = False
  }

-- | Print the IR to standard error around passes.
enableIRPrinting :: PassManager -> IRPrintingConfig -> IO ()
enableIRPrinting pm IRPrintingConfig{..} = do
  let before = fromBool printBeforeAll
      after = fromBool printAfterAll
      moduleScope = fromBool printModuleScope
      onChange = fromBool printAfterOnlyOnChange
      onFailure = fromBool printAfterOnlyOnFailure
  [C.block| void {
    MlirOpPrintingFlags flags = mlirOpPrintingFlagsCreate();
    mlirPassManagerEnableIRPrinting($(MlirPassManager pm),
                                    $(bool before), $(bool after),
                                    $(bool moduleScope), $(bool onChange),
                                    $(bool onFailure), flags,
                                    mlirStringRefCreate(NULL, 0));
    mlirOpPrintingFlagsDestroy(flags);
  } |]

--------------------------------------------------------------------------------
-- Transform passes

--------------------------------------------------------------------------------
-- Conversion passes

addConvertMemRefToLLVMPass :: PassManager -> IO ()
addConvertMemRefToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionFinalizeMemRefToLLVMConversionPass())
  } |]

addConvertArithToLLVMPass :: PassManager -> IO ()
addConvertArithToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionArithToLLVMConversionPass())
  } |]

addConvertControlFlowToLLVMPass :: PassManager -> IO ()
addConvertControlFlowToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionConvertControlFlowToLLVMPass())
  } |]

addConvertFuncToLLVMPass :: PassManager -> IO ()
addConvertFuncToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionConvertFuncToLLVMPass())
  } |]

addConvertUBToLLVMPass :: PassManager -> IO ()
addConvertUBToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionUBToLLVMConversionPass())
  } |]

addConvertVectorToLLVMPass :: PassManager -> IO ()
addConvertVectorToLLVMPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionConvertVectorToLLVMPass())
  } |]

addConvertReconcileUnrealizedCastsPass :: PassManager -> IO ()
addConvertReconcileUnrealizedCastsPass pm =
  [C.exp| void {
    mlirPassManagerAddOwnedPass($(MlirPassManager pm), mlirCreateConversionReconcileUnrealizedCastsPass())
  } |]
