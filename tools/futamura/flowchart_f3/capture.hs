{-# LANGUAGE OverloadedStrings #-}
module Main (main) where

import Flowchart.AST (Value(..), Program)
import Flowchart.DivisionCalculator (programStaticVars)
import Flowchart.DSL (prog, list, s, pair, int)
import Flowchart.Interpreter.EvalState (runEvalMonad)
import Flowchart.Interpreter.Interpreter (interpretValues, evalExpr)
import Flowchart.Mix (mix)
import Flowchart.TestPrograms (generatedTuringMachineCompilerProgram, mixedTuringProgram, mixedSearchProgram)
import Turing.Interpreter (turingInterpreter)
import Turing.TestPrograms (replaceFirstOne)
import System.Environment (getArgs)

value expr = either (error . show) id (runEvalMonad (evalExpr expr))

emit path datum = writeFile path (show datum)

program :: Program -> [Value] -> Value
program src args = either (error . show) id (runEvalMonad (interpretValues src args))

main :: IO ()
main = do
  [stage] <- getArgs
  let mixDivision = programStaticVars mix ["program", "staticVars"]
      tmDivision = programStaticVars turingInterpreter ["q"]
      for src division = list [pair (s "program") (prog src), pair (s "staticVars") division]
      guestBindings = value (list [pair (s "q") replaceFirstOne])
      compilerBindings = value (for turingInterpreter tmDivision)
      generatorBindings = value (for mix mixDivision)
      turingTapes = [[1,1,0,1,0,1], [0,1], [1,0], [1,1,1,0,0], [0]]
      nativeTapes = [value (list (int <$> tape)) | tape <- turingTapes]
      nativeObservations = [program turingInterpreter [value replaceFirstOne, tape] | tape <- nativeTapes]
  case stage of
    "capture" -> do
      emit "f1.prog" $ program mix [value (prog turingInterpreter), value tmDivision, guestBindings]
      emit "f2.prog" $ program mix [value (prog mix), value mixDivision, compilerBindings]
      emit "f3.prog" $ program mix [value (prog mix), value mixDivision, generatorBindings]
      emit "expected-compiler.prog" $ Prog generatedTuringMachineCompilerProgram
      emit "expected-target.prog" $ Prog mixedTuringProgram
      emit "wrong-target.prog" $ Prog mixedSearchProgram
      emit "compiler-input.values" [compilerBindings]
      emit "self-input.values" [generatorBindings]
      emit "target-input.values" [guestBindings]
      emit "tapes.values" [[tape] | tape <- nativeTapes]
      emit "native-results.values" nativeObservations
    _ -> error "unknown capture mode"
