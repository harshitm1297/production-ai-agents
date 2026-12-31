# Making a birthday story with a GPU media agent

I built a small media factory for a personal birthday film. The brief follows a fictional couple in Utrecht: a man surprises his girlfriend with a canal-side home and gold jewelry. Five story moments each have two versions, one photorealistic and one with storybook hamsters. The deliverable is ten short clips that can be assembled into a 50-second preview.

The system starts with ten JSONL records. Each record has an ID, a shot brief, a motion prompt and a style. Sana generates keyframes on a Nebius GPU Job; a review step selects images; Wan animates those images on another GPU Job. PydanticAI tools inspect assets and labels, review keyframes and submit asynchronous image or video Jobs. The agent's one-record pilot actually submitted a Sana Job, saved its ID, observed its completion and declined a duplicate submission. The pilot image matched the original selected keyframe byte for byte.

All ten final clips were saved in Nebius Object Storage and passed full decode checks. The p95 measured video generation time was **77.94 seconds per clip**; loading Wan once took **1,054.04 seconds** before the batch. The project compute estimate is a **$4.7612 lower bound**, or **$0.4761 per human-accepted video**. The report excludes storage, attached disk, API use, image edits and taxes. An [interactive dashboard](evidence/dashboard.html) shows timing and cost allocations per input.

Reliability mattered as much as generation. I deliberately stopped a three-image Sana run after two images had been written. A replacement Job generated only the third image; SHA256 hashes proved the two saved images were unchanged. A different failure taught a practical lesson: the first Wan Job ran out of space while downloading a 126 GB model onto a 100 GiB disk. I cancelled it, increased the disk to 250 GiB and completed the batch.

The user's human review accepted all ten selected keyframes. A separate vision judge agreed on the five hamster images and rejected the five human images, often flagging the man's skin tone or a missing canal. I kept that 50% judge–human agreement visible instead of silently changing the labels. Six selected keyframes also required editorial image edits after Sana generation; their provenance and hashes are recorded.

The [source and run guide](README.md), [input records](records.jsonl), [contact sheet](samples/keyframes-contact-sheet.jpg), [silent video preview](samples/utrecht-birthday-story-silent.mp4) and [evaluation evidence](evidence) are public. The preview has no soundtrack, the selected keyframes have human labels but the clips do not have separate human labels, and historical GPU model snapshots were not recorded at revision level. Those are the clearest next improvements.

If sharing this project publicly, link this write-up and the repository in a social post. No social post has been published by this repository.
