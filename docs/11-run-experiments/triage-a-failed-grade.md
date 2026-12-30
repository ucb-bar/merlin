# Triage a failed grade

A round can fail because the compiler is wrong or because the **grader** broke. After this page you can tell the two apart and turn a real failure into a regression test.

## 1. Freeze the round

Keep the snapshot, the verdict, the hashes of inputs and executable, the seed, the tool versions, the logs and the audit of the round. Replay into a new output directory, never into the run.

## 2. Classify before you spend another turn

| What happened | What it means | What to do |
|---|---|---|
| A tier crashed, timed out or printed no verdict | Grader error. It says nothing about the compiler | Reproduce with the recorded command, repair the setup, then check the machine again |
| The audit found a violation | The author touched something it must not | Review the sandbox before anything else |
| A check failed | The compiler ran and is wrong | Continue with step 3 |

The machine check takes the study and runs in the same environment as the run:

```sh
merlin agent doctor "$study" --design gemmini
```

## 3. Follow one failing check

Take one check and follow it from the source IR to placement, to the emitted commands and to the memory ranges that were executed. Look at four things separately: the outputs, the work that reached the device, the status of the proof and the timing. A correct output alone shows neither that the device did the work nor that the timing is valid. Write down the first obligation that fails.

## 4. Keep the input

Keep the failing input as a negative control. Add a regression test that rejects the original error and accepts a legal alternative. Grade the unchanged input again, then change the shape or the seed and run the whole group of gates.

## 5. Record both verdicts

Record the revision and the verdicts before and after. A repair made for diagnosis is not part of the experiment it came from: start each new study from its declared seed.

Next: [Read the records of a run](read-the-records-of-a-run.md)
