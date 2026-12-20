# Training data policy

## What qualifies

For the first dataset, use only original procedural geometry, materials, lighting and motion generated with open-source tools. Keep seeds and scene files reproducible. No scraped media, external textures, photographic environment maps, human assets, audio or model-generated teacher samples. Apply the same standard to training, validation, test sets, conditioning images and derived caches.

Reject the entire clip if any frame contains a person or a recognizable human face, including silhouettes of people, reflections, portraits, statues, illustrations, screens and distant figures. Reject uncertain cases. Never salvage a rejected clip by blurring, masking, cropping or dropping frames. Fix the source scene and render a new candidate.

## Review before use

1. Record the creator, source, rights evidence, scene version, seed, asset inventory, permitted uses, license, file hash and scene split. Verify permission for training, modification, redistribution and public release. Keep private records separate from public metadata.
2. Inspect the scene and its assets. Decode every frame at source resolution. Check the whole sphere using overlapping perspective tiles, including the wrap boundary and both poles. Run local face and person detection on all views without identifying anyone or retaining face embeddings. Reject any flagged or unreadable clip. Record tool versions, settings, frame counts and coverage.
3. Require a human reviewer to check every frame across the full sphere, including reflections. Record the review date and decision against the exact file hash. Automated detection can miss faces. Missing evidence, incomplete checks or uncertainty block approval.
4. Only reviewed hashes may enter the approved manifest. Training must read exclusively from that manifest and verify hashes before caching. Recheck transformed clips and tie caches to approved versions. Never train from an intake directory. Keep the manifest empty until these checks are implemented and completed.
5. Publish a dataset card, sanitized provenance, license, limitations and a reporting channel with each release. If a missed face or rights issue surfaces, suspend affected releases, remove the clip and derived caches, trace impacted runs and retrain from an unaffected checkpoint before republishing.

## Future sources

Outside footage requires a policy update before intake. Require documented, voluntary contributions with explicit permission for ML training and public redistribution, lawful capture, and checks for private spaces, plates and identifying details. Strip audio and sensitive metadata. A permissive copyright license alone does not establish consent. Never publish rejected content, biometric information, private agreements or precise private locations.

## Model provenance

Keep pretrained benchmarks separate from the approved dataset. Document upstream models, versions and training-data gaps. Do not use unverified weights, embeddings or distillation targets in any run described as face-free throughout its training history. Review generated examples separately before publication. A screened dataset cannot guarantee face-free inference.
