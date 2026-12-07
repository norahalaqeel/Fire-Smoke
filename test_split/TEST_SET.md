# Indoor evaluation split (750 images)
Arya Krisna Putra, Indoor Fire Smoke Dataset v1, https://doi.org/10.5281/zenodo.15826133, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Use only the published test folder. The sorted paths are relative to the folder containing test/. Verify with sha256sum -c test_files.sha256 in this directory. Commit the list and checksum together before final evaluation. If membership changes, regenerate both before evaluation.
 
These indoor scenes include kitchens and rooms viewed at close range, unlike the distant hillside examples in D-Fire. Some frames show similar scenes. A different host alone does not establish independence. At a 64-bit dHash distance of at most 6, 289 training pairs and 84 validation pairs involved 33 distinct indoor images. Visual review of all 373 pairs found no clear duplicates. All 750 were retained. This screen can miss crops or related video frames. Never tune on the test split.

To reproduce the evaluation copy, keep all images unchanged. Visual inspection of 60 examples indicates source ID 0 is fire and 1 is smoke. Swap the first token of every YOLO row once to match D-Fire. For a_0161_jpg.rf.c9c17784af0801503f12cdecfc1a8871.jpg clip the right edge to 1 and recompute center and width. All other coordinates remain unchanged. The prepared ZIP already includes these changes.

750 images, 326 labeled fire alone, 358 smoke alone, 66 both. 541 fire boxes and 505 smoke boxes. No image lacks both labels. Report the clean-image false-alarm rate separately on a documented held-out negative set. 

## Separate negative evaluation
Use Kaggle sayedgamal99/smoke-fire-detection-yolo v1, relative to data/. Keep test images with an existing blank label. Rank by ascending SHA-256 of UTF-8 CpE433-v1/ followed by the filename. Take the first 250 of 2005, then sort paths. Check labels visually before freezing. These are in-domain negatives. Report the fraction of these images with any fire or smoke prediction at fixed validation thresholds separately from indoor metrics. The combined inventory uses indoor/ and dfire/ as source prefixes. Verify each list with sha256sum -c on its checksum file. Commit before testing.
