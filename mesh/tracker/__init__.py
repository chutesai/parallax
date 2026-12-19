"""Syncer-side master tracker (STATELESS_FLEET.md).

The tracker materializes the cold-start canonical base by replaying committed
sync streams through THE TRAINER'S OWN apply code (P7: one implementation of
every algebra). Nothing in this package Contributes on any lane; every
consumer here is a pure, out-of-band replayer.
"""
