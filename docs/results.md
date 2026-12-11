# Evaluation notes

## Protocol

The four LM-O object IDs are 1 (ape), 5 (can), 8 (driller), and 10 (eggbox). All 754 corresponding target instances in `test_targets_bop19.json` were included. The segmentation converter used 1,920 isolated synthetic renders for training and 384 for synthetic validation, with a per-class contiguous view-index split. None of the real test frames entered the synthetic training or validation sets.

A pose is successful if its maximum symmetry-aware surface distance (MSSD), evaluated on the official evaluation mesh, is at most 10% of the object diameter. Eggbox's annotated discrete symmetry is included. Each target counts once, including missing detections, failed registration, and rejected poses. This protocol reports a single MSSD threshold on a subset of classes. BOP leaderboard evaluation additionally aggregates other thresholds and error metrics.

Each registration group starts with up to four seeded FPFH + RANSAC attempts. Coarse and first ICP refer to the first candidate for which coarse registration and ICP both produced positive fitness. The ICP-fitness and depth-score selectors use the same candidate pool. The depth gate discards candidates whose score is zero or negative. Seeded parallel Open3D RANSAC can still vary across runs.

## Geometry with reference visible masks

| Stage | Successful / 754 | Success rate |
| --- | ---: | ---: |
| Paired coarse RANSAC | 2 | 0.27% |
| Paired point-to-plane ICP | 53 | 7.03% |
| Maximum ICP fitness, up to four attempts | 156 | 20.69% |
| Maximum visible-depth score, same pool | 155 | 20.56% |
| Depth score with positive-support gate | 154 | 20.42% |

With the depth gate, 369 poses were returned and 154 passed the error threshold. The other 385 targets comprise 16 targets without a valid registration candidate and 369 targets with a candidate rejected by the gate.

| Visible fraction | Targets | First ICP | Best ICP fitness | Depth-ranked and gated |
| --- | ---: | ---: | ---: | ---: |
| Below 60% | 153 | 3 | 6 | 6 |
| At least 60% | 601 | 50 | 150 | 148 |

Testing several hypotheses increased success compared with first ICP. The equal-budget comparison favored ICP fitness by one target before gating, so this run provides no evidence that depth scoring improves pose accuracy over ICP fitness. A positive depth score indicates some support, and severe occlusion can still leave many plausible but incorrect poses.

## Original synthetic-only front end

The YOLO26n-seg run trained for 20 epochs at 416×416, batch 16, on an RTX 5060. The last epoch reached 0.976 mask mAP50–95 on the synthetic validation split. Real LM-O performance is measured below.

The selected checkpoint produced a class-matched mask above confidence 0.20 for 284 of 754 targets. 0 masks reached IoU ≥ 0.50 (0.00% target-level recall). This uses a known target list and does not count false positives outside that list.

| Object | Targets | Mask IoU ≥ 0.50 | Successes, reference mask | Successes, predicted mask |
| --- | ---: | ---: | ---: | ---: |
| Ape | 175 | 0 | 44 | 0 |
| Can | 199 | 0 | 45 | 0 |
| Driller | 200 | 0 | 39 | 0 |
| Eggbox | 180 | 0 | 26 | 0 |

With predicted masks, single ICP succeeded on 0/754; best ICP fitness on 0/754; depth ranking before gating on 0/754. With the positive-depth-support gate, 22 poses were returned and 0/754 met the error threshold (0.00%).

Miss and failure counts before depth gating: no prediction for target class (470), no valid registration candidate (15), too few valid visible depth points (1).

Real-image segmentation took a median 16.0 ms for 200 distinct frames on GPU, including the prediction wrapper. Geometry and metric calculation took a median 2611.3 ms per attempted target, using Open3D 0.19.0 and the C++ geometry library. These times exclude frame loading and the one-time CAD mesh and feature preparation. One RGB forward pass is shared across classes in the same frame.

PyTorch checkpoint SHA-256: `e9de8e2c38c8f5643a41d68860503075e250d2a76053fafd6523349af67dba94`.

The best same-class predicted mask IoU in the original synthetic-only run was 0.182 on frame 984 (driller). The segmentation and registration outputs make this domain gap observable. A threshold adjustment alone would leave the model with poor mask overlap on this real test set.

For a selected mask-assisted demo, LM-O frame 1103, can, the same CLI consumed the external visible mask and generated a transform, a projected box, and a transformed CAD point cloud. Comparing that transform with the reference afterwards gave 2.67 mm MSSD, against a 20.14 mm success threshold. This single example illustrates outputs; aggregate geometry performance is reported above.

CPU ONNX Runtime and CPU PyTorch produced two pixel-identical masks on frame 307. This checks export parity for one frame.

## Real-domain adaptation protocol

In failure analysis, the four synthetic training classes had median box areas 3.25–7.36 times the corresponding box areas in the LM-O test sequence. On frame 984, the model included the driller and several surrounding objects in a single mask. The first correction trained on independent real LM captures and added clutter and overlap through foreground copy-paste.

The adaptation source was the [LM BOP19 archive](https://huggingface.co/datasets/bop-benchmark/lm/tree/main), with LM source sequences 1, 5, 8, and 10. LM-O originates from sequence 2. Each LM source sequence contributed 130 training frames sampled from the first 80% and 35 validation frames sampled from the last 20%. Exact decoded RGB SHA-256 checks found no shared image between training, validation, and the 200 LM-O test frames. The LM-O test statistics and images above were used for failure analysis. No LM-O images, masks, or pose labels were used for fitting or checkpoint selection.

The intermediate LM checkpoint was fine-tuned for up to 24 epochs on 520 original frames and 520 copy-paste composites. A serialization check was then added because a single polygon can fill holes or omit fragments in an occlusion mask. Each retained composite polygon is rasterized at source resolution and checked against its post-occlusion mask; IoU below 0.90 triggers regeneration. The corrected run starts from the intermediate checkpoint and uses 10 additional epochs with the regenerated training data. Both runs select their checkpoint using the independent LM validation split.

## Corrected end-to-end results

The corrected front end reached **114/754 mask matches (15.12%)** and **26/754 successful automatic poses (3.45%)**.

| Front end | Targets | Mask IoU ≥ 0.50 | Pose successes, depth gate |
| --- | ---: | ---: | ---: |
| Synthetic-only YOLO26 | 754 | 0 | 0 |
| Intermediate LM adaptation | 754 | 175 | 28 |
| Corrected LM adaptation | 754 | 114 | 26 |
| Reference visible mask | 754 | 754 | 154 |

The verified polygon-label recipe improved label fidelity but returned two fewer successful poses than the intermediate checkpoint at the same operating threshold. The checkpoint with verified labels was retained for the corrected CLI route.

All automatic evaluations select the top-confidence prediction for each target class at confidence 0.20. All 754 manifest targets remain in each denominator. This measures target-level recall and pose success.

| Object | Targets | Corrected masks | Corrected pose successes |
| --- | ---: | ---: | ---: |
| Ape | 175 | 15 | 4 |
| Can | 199 | 19 | 6 |
| Driller | 200 | 25 | 2 |
| Eggbox | 180 | 55 | 14 |

The corrected model reached best visible-mask mAP50–95 of 0.769 on the independent LM validation sequence blocks. On LM-O, maximum ICP fitness yielded 26/754 successful poses with the same candidate pool. The positive-support depth gate returned 59 poses. Differences between selectors reflect both the ranking policy and, for the gated result, candidate rejection.

The automatic CLI demo used CPU ONNX Runtime on LM-O frame 1103 and selected object class 10. Comparing the returned transform with the annotation after inference gave **3.77 mm MSSD** against a 16.46 mm threshold.

Corrected checkpoint SHA-256: `bd3d3062de0fc19b094bb9bd501579aecdab8bc6cec61c47d706a571d51552d5`.

## Native geometry check

On LM-O scene 2, frame 307, ape, both paths produced matching backprojected points and an identical depth score for 30,000 CAD samples. On Windows 11 and AMD Ryzen 7 9700X, one run with 20 warmups and 150 timed calls per implementation reported the following median latencies, including the Python wrapper.

| Operation | NumPy | C++17 via ctypes |
| --- | ---: | ---: |
| Masked backprojection, 640×480 depth | 0.516 ms | 0.386 ms |
| Visible-depth score, 30,000 CAD samples | 2.661 ms | 0.789 ms |

These numbers cover isolated kernels. The registration pipeline still spends most of its time in Open3D candidate generation and refinement.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m objectpose.benchmark_native data/lmo "$native"
```

## Data fingerprints

| Input | SHA-256 |
| --- | --- |
| `lmo_base.zip` | `d0e99cf6ab1acef7040a56ddf1f5b3d486449ef7b9927ce7898a62b07dee08e2` |
| `lmo_models.zip` | `48e4cbe0aac6c2d2da03339d5110496b2fb1201a16043f9e04ae85a5022a7842` |
| `lmo_test_bop19.zip` | `42d7a15f317476ca3980ee7ec0344b691cbadc796835f0b14f72c89a1dcec421` |
| `lmo_train.zip` | `00d71d0372ccd95fd68236ca89ab1ce32ed641fc11ae30df7c551b3721b691e0` |
| `yolo26n-seg.pt` | `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f` |

## Reference matching and multi-view registration

The live automatic pipeline returned 494 poses across 754 LM-O targets. **343/754 (45.49%)** met the same symmetry-aware MSSD threshold. Among returned target-class poses, 151 exceeded the error threshold, giving 69.43% precision on this target list.

| Front end | Pose initialization | Correct masks (IoU ≥ 0.50) | Returned target poses | Correct poses |
| --- | --- | ---: | ---: | ---: |
| YOLO26 adapted, confidence 0.20 | FPFH | 114 | 59 | 26 |
| YOLO26 adapted, confidence 0.005 | 252 CAD views | 282 | 373 | 213 |
| FastSAM + DINOv2, depth support > 0 | 252 CAD views | 500 | 547 | 345 |
| FastSAM + DINOv2, depth support > 0.25 | 252 CAD views | 500 | 494 | 343 |
| Public BOP CNOS masks | 252 CAD views | 616 | 688 | 431 |
| Reference visible masks | FPFH | 754 | 369 | 154 |
| Reference visible masks | 252 CAD views | 754 | 718 | 516 |

The public CNOS predictions are an external segmentation comparator. The main FastSAM + DINOv2 row runs inference directly from each RGB frame and uses no precomputed detection file. Mask IoU and pose error are computed afterwards using the reference annotations.

| Class | Targets | Correct masks | Correct poses | Incorrect returned poses |
| --- | ---: | ---: | ---: | ---: |
| Ape | 175 | 150 | 89 | 69 |
| Can | 199 | 131 | 95 | 16 |
| Driller | 200 | 107 | 74 | 32 |
| Eggbox | 180 | 112 | 85 | 34 |

The RGB frontend generates class-agnostic FastSAM masks, embeds the masked crops with DINOv2, and assigns the class with the highest mean cosine similarity among its five nearest reference views. The 520 reference views are from LM scenes 1, 5, 8, and 10. LM-O test scene 2 is excluded. A cosine threshold of 0.65 retained 129/140 correct top-class masks in separate LM validation, compared with 132/140 at 0.50. The validation count of incorrect raw proposals fell from 12,826 to 1,030.

The depth score rewards visible CAD samples that align in the instance mask and penalizes samples in front of observed surfaces. Using the 140-frame independent RGB-D validation set, the 0.25 gate preserved 121/123 valid poses and returned 125 poses, compared with 130 returned using the positive-support gate. It was selected as the strictest tested step of 0.05 retaining at least 97% of validation successes. The same gate was then applied to the LM-O targets.

The view registrar estimates one translation per selected rotation from the median scene points and the synthetic visible surface, with a bounded axial correction. It scores 252 rotations and refines up to 12 two-stage partial-surface ICP hypotheses. The FPFH route attempts four RANSAC initializations, so the cross-method comparison uses different hypothesis budgets. The final run measured 304.7 ms median RGB segmentation per frame on RTX 5060 and 164.6 ms median pose processing per attempted target on the Ryzen 7 9700X, with the C++ scoring library.

A single-frame CLI invocation was also evaluated independently of the benchmark runner. Frame 1103 returned 4 poses, all within their object-specific MSSD thresholds. The measured errors were 4.20 mm, 5.88 mm, 3.71 mm, 7.11 mm. This selected frame illustrates the pipeline; the table uses the full test target list.

The reference bank stores the DINOv2 weights/config hashes, crop schema, selected frame manifest hash, decoded reference RGB/mask hash and source sequence IDs. The live evaluation JSON records the FastSAM weights and bank identities along with the reported thresholds.

[CNOS method](https://nv-nguyen.github.io/cnos/) · [BOP public CNOS mask archive](https://huggingface.co/datasets/bop-benchmark/bop_extra/blob/main/default_detections/classic_bop23_model_based_unseen/cnos-fastsam/cnos-fastsam_lmo-test_3cb298ea-e2eb-4713-ae9e-5a7134c5da0f.json) · [LM BOP archives](https://huggingface.co/datasets/bop-benchmark/lm/tree/main)

## Occlusion and coverage evaluation

All LM-O rows below use the same 754 targets, mask score floor of 0.65, positive depth-support gate of 0.25, and success criterion of MSSD ≤ 10% of the CAD diameter. The mask column measures target-level recall at IoU ≥ 0.50.

| Input and registration | Matched masks | Returned poses | Successful poses | Success / 754 | Successful / returned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-scale FastSAM + DINOv2, 252 views | 500 | 494 | 343 | 45.5% | 69.4% |
| Same single-scale predictions replayed, 720 views + reverse ICP | 500 | 502 | 388 | 51.5% | 77.3% |
| Two-scale FastSAM + DINOv2, 720 views + reverse ICP | 549 | 538 | 415 | 55.0% | 77.1% |

The two-scale row performs live segmentation from RGB. Its 1024 + 640 proposal setting was chosen on independent LINEMOD validation and verified before LM-O scoring. The finer grid and the extra ICP pass were changed together. The reverse pass fits measured camera points to projected, depth-supported CAD surfaces and converts the result back into model-to-camera coordinates. The released reports omit the mixed forward/reverse fitness comparison because those metrics divide by different point clouds.

| Measured setting | Targets | Previous successful poses | New successful poses |
| --- | ---: | ---: | ---: |
| LM-O, annotated visible fraction below 60% | 153 | 3 | 7 |
| LM-O, annotated visible fraction at least 60% | 601 | 340 | 408 |
| Independent source sequences, held-out frame blocks with high visibility | 140 | 121 | 128 |

The independent frame blocks returned 130 poses and 128 met the threshold. The source sequences are separate from the LM-O test sequence, and the validation blocks are disjoint from the corresponding reference-bank frames. An additional diagnostic with synthetic mask and depth occlusion compared registration using the same visible masks on 140 independent frames. The 252-view route succeeded on 61/140, the 720-view route on 68/140, and the 720-view plus reverse ICP route on 79/140. The synthetic experiment isolates the pose stage.

The LM-O run returned 123 inaccurate poses and remains unreliable under heavy occlusion. Median frontend time was 511.0 ms per distinct RGB frame, plus 374.9 ms median geometry time per attempted target, on the RTX 5060 and Ryzen 7 9700X test system. Frame 1103 directly produced four successful model-to-camera poses in the CLI, with MSSD between 3.55 and 6.46 mm. The example is selected for reproducibility. The table includes all targets.

Two other alternatives were tested on independent frame blocks. The registered SIFT/PnP reference probe produced at least one correct candidate in 43/140 view pairs and recovered one failure from the baseline with reference masks. In the single-candidate FoundationPose refinement probe, 123 poses passed the gate and error limit versus 128 with the existing geometric route. Neither alternative is used by the released pipeline. [FoundationPose paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Wen_FoundationPose_Unified_6D_Pose_Estimation_and_Tracking_of_Novel_Objects_CVPR_2024_paper.html)

## Same-target comparison with public BOP submissions

Every row below uses the four project classes and all 754 instances on the same LM-O BOP19 target list. Public pose CSVs are re-scored locally, keeping the highest-confidence pose for each target and using the same evaluation mesh and symmetry-aware MSSD calculation. Missing predictions count as failures. The threshold is 0.10 times the CAD diameter.

| Method or input | Successful / 754 | MSSD recall at 0.10d | Successful / 153 below 60% visible |
| --- | ---: | ---: | ---: |
| ObjectPose, live two-scale frontend | 415 | 55.0% | 7 |
| ObjectPose, optional gated YOLO fallback replay | 435 | 57.7% | 8 |
| ObjectPose geometry with public CNOS predicted masks | 474 | 62.9% | 15 |
| ObjectPose geometry with labelled visible masks | 559 | 74.1% | 34 |
| GPose2023, public submission | 569 | 75.5% | 78 |
| SRTP-FoundationPose-Unseen, public submission | 597 | 79.2% | 69 |
| HACKPose, public submission | 618 | 82.0% | 79 |
| Flose, public submission | 652 | 86.5% | 93 |

The public results provide performance references. Their training, detection inputs, and compute budgets differ. The rows with supplied masks isolate the pose stage and are not automated ObjectPose frontend results. The official league metric combines VSD, MSSD and MSPD across multiple thresholds and all LM-O classes. On the official known-object localization board, the Flose and GPose2023 submissions reported AR of 86.1% and 79.4%, respectively. The table above is a separate comparison with one error threshold. [BOP evaluation rules](https://bop.felk.cvut.cz/challenges/bop-challenge-2023/) · [GPose2023](https://bop.felk.cvut.cz/sub_info/5398/) · [FoundationPose submission](https://bop.felk.cvut.cz/sub_info/55080/) · [HACKPose](https://bop.felk.cvut.cz/sub_info/43798/) · [Flose](https://bop.felk.cvut.cz/sub_info/34231/)

The public CNOS replay uses the same pose registrar and depth gate as the two-scale frontend. Reference masks raise high-visibility successes from 408 to 525 out of 601, while severe occlusion still reduces geometry performance. This separates proposal coverage from partial-view pose ambiguity.

The optional frontend runs an adapted YOLO model when the reference frontend has no accepted pose for a class. All secondary candidates must exceed the 0.40 visible-depth gate and an accepted primary result takes precedence. Replaying the separate evaluated branch predictions recovered 20 additional successful poses and returned 15 additional inaccurate poses. The combined precision among returned target poses was 435/573 (75.9%), versus 415/538 (77.1%) from the primary path. The comparison measures the coverage trade-off. A live CLI invocation independently recovered the driller in frame 837 through this fallback, with MSSD of 5.53 mm.
