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

{-|
Access to the MLIR diagnostic engine: installing scoped handlers, inspecting
diagnostics, collecting them as Haskell values and emitting new ones.
-}
module MLIR.Native.Diagnostics (
    -- * Diagnostics
    Diagnostic,
    Severity(..),
    getDiagnosticSeverity,
    getDiagnosticLocation,
    getDiagnosticNotes,
    showDiagnostic,
    -- * Handlers
    DiagnosticHandler,
    withDiagnosticHandler,
    -- * Collecting diagnostics
    DiagnosticInfo(..),
    toDiagnosticInfo,
    collectDiagnostics,
    -- * Emitting diagnostics
    emitError,
    emitWarning,
    emitRemark,
  ) where

import qualified Data.ByteString as BS
import qualified Language.C.Inline as C

import Control.Exception (bracket)
import Control.Monad
import Data.IORef
import Foreign.Ptr

import MLIR.Native
import MLIR.Native.FFI
import MLIR.Native.Callback

C.context $ C.baseCtx <> mlirCtx

C.include "mlir-c/IR.h"
C.include "mlir-c/Diagnostics.h"
C.include "mlir-c/Pass.h"
C.include "mlir-c/Rewrite.h"

C.verbatim stringCallbackDecl
C.verbatim callbackDecls

-- | The severity of a 'Diagnostic'.
data Severity = Error | Warning | Note | Remark
                deriving (Eq, Ord, Show, Enum, Bounded)

-- | Returns the severity of the diagnostic.
getDiagnosticSeverity :: Diagnostic -> IO Severity
getDiagnosticSeverity diag = do
  raw <- [C.exp| int { (int)mlirDiagnosticGetSeverity($(MlirDiagnostic diag)) } |]
  case raw of
    0 -> return Error
    1 -> return Warning
    2 -> return Note
    3 -> return Remark
    _ -> error $ "Unknown MlirDiagnosticSeverity: " <> show raw

-- | Returns the location the diagnostic is attached to.
getDiagnosticLocation :: Diagnostic -> IO Location
getDiagnosticLocation diag =
  [C.exp| MlirLocation { mlirDiagnosticGetLocation($(MlirDiagnostic diag)) } |]

-- | Returns the notes attached to the diagnostic.
getDiagnosticNotes :: Diagnostic -> IO [Diagnostic]
getDiagnosticNotes diag = do
  n <- [C.exp| intptr_t { mlirDiagnosticGetNumNotes($(MlirDiagnostic diag)) } |]
  forM [0 .. n - 1] \i ->
    [C.exp| MlirDiagnostic { mlirDiagnosticGetNote($(MlirDiagnostic diag), $(intptr_t i)) } |]

-- | Render the diagnostic message (without location or notes).
showDiagnostic :: Diagnostic -> IO BS.ByteString
showDiagnostic diag = showSomething \ctx -> [C.exp| void {
    mlirDiagnosticPrint($(MlirDiagnostic diag), HaskellMlirStringCallback, $(void* ctx))
  } |]

-- | A diagnostic handler. Returning 'Success' marks the diagnostic as handled;
-- returning 'Failure' passes it on to the previously installed handler.
-- The 'Diagnostic' must not be used after the handler returns.
type DiagnosticHandler = Diagnostic -> IO LogicalResult

-- | Run an action with a diagnostic handler attached to the context.
-- Handlers attached later take precedence. If the handler throws, the
-- diagnostic is treated as unhandled and the exception is rethrown once the
-- action completes.
withDiagnosticHandler :: Context -> DiagnosticHandler -> IO a -> IO a
withDiagnosticHandler ctx handler action = do
  slot <- newErrorSlot
  let callback :: Callback1
      callback p = guarded slot 0 $
        logicalResultToCInt <$> handler (DiagnosticPtr $ castPtr p)
      attach = do
        userData <- newUserData callback
        [C.exp| uint64_t {
          mlirContextAttachDiagnosticHandler($(MlirContext ctx),
                                             HaskellMlirDiagnosticHandler,
                                             $(void* userData),
                                             HaskellMlirFreeUserData)
        } |]
      detach handlerId = [C.exp| void {
          mlirContextDetachDiagnosticHandler($(MlirContext ctx), $(uint64_t handlerId))
        } |]
  propagatingErrors [slot] $ bracket attach detach (const action)

-- | A Haskell copy of a 'Diagnostic' that remains valid after its handler
-- returns.
data DiagnosticInfo = DiagnosticInfo
  { diagSeverity :: Severity
  , diagLocation :: BS.ByteString  -- ^ The location, as printed by MLIR.
  , diagMessage  :: BS.ByteString
  , diagNotes    :: [DiagnosticInfo]
  } deriving (Eq, Show)

-- | Copy the contents of a 'Diagnostic'.
toDiagnosticInfo :: Diagnostic -> IO DiagnosticInfo
toDiagnosticInfo diag =
  DiagnosticInfo <$> getDiagnosticSeverity diag
                 <*> (getDiagnosticLocation diag >>= showLocation)
                 <*> showDiagnostic diag
                 <*> (getDiagnosticNotes diag >>= mapM toDiagnosticInfo)

-- | Run an action, capturing (and suppressing) every diagnostic emitted in
-- the context while it runs. Diagnostics are returned in emission order.
collectDiagnostics :: Context -> IO a -> IO (a, [DiagnosticInfo])
collectDiagnostics ctx action = do
  ref <- newIORef []
  let handler diag = do
        info <- toDiagnosticInfo diag
        atomicModifyIORef' ref \xs -> (info : xs, ())
        return Success
  result <- withDiagnosticHandler ctx handler action
  (result,) . reverse <$> readIORef ref

-- | Emit an error diagnostic at the given location.
emitError :: Location -> BS.ByteString -> IO ()
emitError loc msg = BS.useAsCString msg \msgPtr ->
  [C.exp| void { mlirEmitError($(MlirLocation loc), $(const char* msgPtr)) } |]

-- | Emit a warning diagnostic at the given location.
emitWarning :: Location -> BS.ByteString -> IO ()
emitWarning loc msg = BS.useAsCString msg \msgPtr ->
  [C.exp| void { mlirEmitWarning($(MlirLocation loc), $(const char* msgPtr)) } |]

-- | Emit a remark diagnostic at the given location.
emitRemark :: Location -> BS.ByteString -> IO ()
emitRemark loc msg = BS.useAsCString msg \msgPtr ->
  [C.exp| void { mlirEmitRemark($(MlirLocation loc), $(const char* msgPtr)) } |]
