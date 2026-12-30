"""Counted command scheduling for a placed device dispatch.

The typed schedule records commands, loops, storage accesses and completion
dependencies. Rewrites and verification operate on this representation before
lowering. The hardware model lives in `schedule.machine`.
"""
