# Packaging and evidence boundaries

The historical bundle was downloaded intact from the selected 2026-10-26 event-fusion run.
Its original nested manifests and checkpoint bytes were preserved. No scientific configuration was retuned.

Portable adaptations:

1. Removed the Google Colab Drive mount from the active training setup.
2. Replaced fixed data/output/cache paths with explicit CLI arguments.
3. Flattened embedded notebook bootstrap copies into eleven readable stage files.
4. Provided standalone validation/test CLI and five-column CSV output.
5. Added package-specific source fingerprints, immutable-bundle checking, fresh runtime contracts and tests.
6. Corrected only the scratch export's historical reference metadata from 0.8320395738203957 to
   the verified 0.8320413436692506; actual model evaluation is unchanged.

The executable inference math is generated from the existing submission library without rewriting preprocessing,
model forward passes, fusion arithmetic, or thresholds. Training keeps the previous fixed recipe and full epoch
selection behavior. Original notebooks and their captured outputs were not regenerated or overwritten.

The old repository context test reported notebook/builder parity failure during packaging. That test also
depended on incompatible packages in a historical tmp directory. Those temporary packages were archived,
not deleted. The delivered smoke test instead exercises the delivered code directly: train-only features,
masking, actual optimization, exact interrupted CPU resume for base/context models, and six-network H5 inference.

Full raw validation replay with the original six weights passed on a fresh local environment.
See the copied verification JSON, probability errors and runtime contract for measured evidence.
An independent second virtual environment installed the two requirements files and ran the extracted ZIP
outside the source tree. Package hashes, all nested bundle manifests, raw validation replay and the complete
smoke test passed again. See `cleanroom_verification/` for those reports and the tested payload manifest.
Only evidence/documentation was added after this replay; executable files and checkpoints were unchanged.
Full six-member scratch convergence and cross-platform bitwise equality were not tested during packaging.
No organizer-scored test result is claimed.
