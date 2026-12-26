# merlin gen

document the current article as it has deviated from the refactor/incremental-migration. 

starting with methdolgy: 
the previous test generation was  largely hand authored for the different backends and lacked structured and broad coverage. 
mx-gemmini also introduced more complexity in how the isa needed to be defined due to the many data formats and configurations. This things are pretty intertwined between isa and test gen since the goal would be to derive the generated tests from an updated isa description. While making this isa description i opted to get started on test gen as well as that was the ony way to test the isa description

I updated the isa descriptions for all the supported accelerators (gemmini, mx-gemmini, atlas) into a standard format, categorizing everything as either compute or memory + the data formats it can operate on. persistent state such as DMA/floating point settings which are preserved across instr are explicity represented as CSRs/state (fully integration WIP). this then gets matched to a "computation" table  which informs us what this computation does (theres also things that don't match but are important, WIP (esp MX formatting, or special ML shit idk abt rn). This informs the framework what ops we can expect to be on the device. (I think its okay for this to not be everything ever. we can update it as we go and if we have a super novel hw target we should ensure its easily extensible)
This information is fed into a library of NN modules and Every design gets the same library of NN modules, as far as they can be captured in its formats. Steps the device can't do run on the host, and the report lists them. The random mixes only use operators the device can run. (I think ima update this so the NN modules are also only relevant ones (rule: if its all host then skip))
less rambly clanker slop if it helps:"""
**Suggested core paragraph**
> Each design lists its operations once: what they compute, in which formats, within which limits. Merlin uses this list to place work on the device, generate tests and grade the compiler. An operation runs on the device only if the generated compiler also supports it."""

Then the functional and perf compiler stages are about the same I theres quite a few bug patches (regarding agent sandbox, grading, etc) here but this remains fundamentally the same. 

other changes(can revert change if poopy)
whole matrix product: OOT gets whole matrix, not pre-chuncked into tiles by merlin. 

Results: working compiler w/ claude sonnet. device gets used tinyllama transformer block works + all the test NN modules. (all 3 targets)

**Theres alot of TODOs but some notables:**
1. QDQ testing/integrating into testgen. not Aten/mlir and needs to be detected and inserted + tested. Also needs to be chosen by the user at a desired granularity in the final compiler. 

2. fully support MX Block scaling and all the different data formats. dang it

3. rtl extraction and drawing the line between what needs to be hand authored in the isa vs what is RTL extracted/considered uarch and the agents problem. and then also making that work

4. correctness/grading. needs to be exact to nums.py + a some herutic tolerance for the final output. can use some more tightening/thinking here.

5. grading again: we expose a test suite to the agent that it can run freely during development to check it work. My current test suite is VERY similar to the grading test suite bcs they use the same coverage logic. I think the grading tests could just have some more randomization + extra cases and we can call this a day? Or expose less to the agent? Some thinking to do here.

6. Something that could be added that I think I have discussed with some of ygs is a verification stage/step where we randomize/have extra test cases for the compiler to be tested on where the focus is ensuring correctness beyond selected tests. It feels like every time (this was case pre-refactor I feel like as well) I want to compile something with an emitted compiler some stupid edge case is hit and then i have to patch it. 
^this is added already but not alot. randomized programs for Aten stuff. 
could also be used during the isa def stage to match behavior with RTL....

7. RTL vs spike. all current runs are done w/ sw sims. Things like RTL bugs (which I have come to accept that every hw target WILL have), or devitation from sw model and RTL will need to be closed by the agent during the final round. I think this could be included in feedback loop... (every so often? only for testing is eh)
particular things that are hard to reason abt are bugs like prev mentioned but also things like synchronization which is often not modeled (correct behavior just occurs) in sw simulators. compiler needs to learn when to add fences and stuff.
**yap**
8. the RTL bugs and earlier point in 4 kinda bring up a point, we could think abt exposing some of these things through commets/notes/spec? to the compiler if its uarch but very important (like sol has to calculate ATLAS delays each time). ig its cool the agent can do it but from tok perspective + this is something very core to the design so maybe we just tell it
