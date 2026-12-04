module Main (main) where

import Flowchart.AST (Value(..), BasicBlock(..), Label(..), Program(..))
import Flowchart.Interpreter.EvalState (runEvalMonad)
import Flowchart.Interpreter.Interpreter (interpretValues)
import System.Environment (getArgs)
import System.Exit (die)
import Text.Read (readMaybe)

readArtifact path = do
  raw <- readFile path
  maybe (die "invalid Haskell Read syntax") pure (readMaybe raw)

apply src inputs = do
  case src of
    Program bindings _
      | length bindings /= length inputs -> die "invalid number of Flowchart arguments"
      | otherwise -> either (die . show) pure (runEvalMonad (interpretValues src inputs))

main :: IO ()
main = do
  [stage, artifact, input] <- getArgs
  wrapper <- readArtifact artifact
  program@(Program vars blocks) <- case wrapper of
    Prog p -> pure p
    _ -> die "expected a Prog-wrapped Flowchart program"
  case stage of
    "generate" -> do
      args <- readArtifact input
      result <- apply program args
      case result of
        Prog _ -> putStr (show result)
        _ -> die "compiler or target generation did not return a program"
    "apply" -> do
      inputs <- readArtifact input :: IO [[Value]]
      values <- mapM (apply program) inputs
      putStr (show values)
    "blocks" -> do
      print vars
      mapM_ (\b@(BasicBlock (Label name) _ _) -> putStrLn (name ++ "\t" ++ show b)) blocks
    _ -> die "unknown execution mode"
