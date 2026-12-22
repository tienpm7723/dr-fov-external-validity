#!/usr/bin/env python
"""Write job lists (for queue_runner.py) and registries for the proposal experiments."""
import sys
import pandas as pd

P = "/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark"
PY = "/home/tien.pham/.conda/envs/dr_retina/bin/python"
ENV = f"env HF_HOME={P}/weights/hf TORCH_HOME={P}/weights/torch"
TR = f"{ENV} {PY} {P}/scripts/p3_train.py --threads {{threads}}"

BACKBONES = {  # name: (arch, lr, wd)
    "resnet18": ("resnet18.tv_in1k", 3e-4, 1e-4), "resnet50": ("resnet50.tv_in1k", 3e-4, 1e-4),
    "densenet121": ("densenet121.tv_in1k", 3e-4, 1e-4), "effnet_b0": ("tf_efficientnet_b0.in1k", 3e-4, 1e-4),
    "effnet_b3": ("tf_efficientnet_b3.in1k", 3e-4, 1e-4), "mobilenetv3": ("mobilenetv3_large_100.ra_in1k", 3e-4, 1e-4),
    "convnext_t": ("convnext_tiny.fb_in22k_ft_in1k", 1e-4, 0.05),
    "vit_s16": ("vit_small_patch16_224.augreg_in21k_ft_in1k", 1e-4, 0.05),
    "swin_t": ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", 1e-4, 0.05),
    "yolo26n": ("yolo:yolo26n", 3e-4, 1e-4), "yolo26s": ("yolo:yolo26s", 3e-4, 1e-4),
}


def write(name, jobs):
    """jobs: list of dict(run, trial, label, backbone, seed, cmd[, use_tta])"""
    df = pd.DataFrame(jobs)
    df.drop(columns="cmd").to_csv(f"{P}/p3/registry/{name}.tsv", sep="\t", index=False)
    with open(f"{P}/p3/jobs/{name}.tsv", "w") as f:
        for j in jobs:
            if j["cmd"]:
                f.write(f"{j['run']}\t0\t{j['cmd']}\n")
    print(name, len(jobs), "registry rows,", sum(bool(j["cmd"]) for j in jobs), "jobs")


def bench():
    jobs = []
    for b, (arch, lr, wd) in BACKBONES.items():
        run = f"bench_{b}_s1"
        jobs.append(dict(run=run, trial="T0", label="baseline", backbone=b, seed=1,
                         cmd=f"{TR} --run_name {run} --arch {arch} --lr {lr} --wd {wd} --seed 1 --eval_sets valid --save_weights 0"))
    write("bench", jobs)


GRID = [(lr, wd) for lr in (1e-4, 3e-4, 1e-3) for wd in (1e-4, 1e-2)]
SEEDS = (1, 2, 3)


def stage1_grid(b):
    """Baseline tuning grid on the Stage 1 backbone (3 lr x 2 wd x 3 seeds); weights kept for the model soup (T13)."""
    arch = BACKBONES[b][0]
    jobs = []
    for lr, wd in GRID:
        for s in SEEDS:
            run = f"s1_{b}_grid_lr{lr:g}_wd{wd:g}_s{s}"
            jobs.append(dict(run=run, trial="T0", label=f"grid lr={lr:g} wd={wd:g}", backbone=b, seed=s,
                             cmd=f"{TR} --run_name {run} --arch {arch} --lr {lr} --wd {wd} --seed {s} --eval_sets valid"))
    write("stage1_grid", jobs)


def stage1(b, lr, wd):
    """All sixteen trials on one backbone, three seeds, validation only. lr/wd = the tuned baseline setting."""
    arch = BACKBONES[b][0]
    base = f"--arch {arch} --lr {lr} --wd {wd} --eval_sets valid"
    two = "--train_sets aptos,ddr"
    T = [  # (trial, label, tag, flags, heavy)
        ("T1", "frame normalisation", "t1_fov", "--input fov224", 0),
        ("T2", "T1 + histogram matching", "t2_fovhm", "--input fovhm224", 0),
        ("T3", "512 px", "t3_512", "--input raw512 --save_weights 0", 1),
        ("T4", "fundus augmentation", "t4_fundusaug", "--aug fundus", 0),
        ("T5", "ordinal loss", "t5_ordinal", "--loss ordinal", 0),
        ("T5", "DahLoss (simplified)", "t5_dah", "--loss dah", 0),
        ("T6", "camera reweighting, APTOS+DDR", "t6_rw2", f"{two} --reweight 1", 0),
        ("T6", "camera reweighting, APTOS only", "t6_rw1", "--reweight 1", 0),
        ("T7", "balanced sampling + dCor, APTOS+DDR", "t7_bal2", f"{two} --balanced 1 --dcor 1", 0),
        ("T7", "balanced sampling + dCor, APTOS only", "t7_bal1", "--balanced 1 --dcor 1", 0),
        ("T8", "camera-adversarial (DANN), APTOS+DDR", "t8_dann2", f"{two} --dann 1", 0),
        ("T8", "GroupDRO, APTOS+DDR", "t8_gdro2", f"{two} --gdro 1", 0),
        ("T10", "second source (DDR)", "t10_ddr", two, 0),
        ("T12", "LP-FT", "t12_lpft", "--lpft_epochs 5", 0),
        ("T13", "SWAD (weight averaging in one run)", "t13_swad", "--swad 1", 0),
        ("T15", "GSAM", "t15_gsam", "--opt gsam", 0),
    ]
    jobs, heavy, post = [], [], []
    for s in SEEDS:
        b0 = f"s1_{b}_grid_lr{float(lr):g}_wd{float(wd):g}_s{s}"
        jobs.append(dict(run=b0, trial="T0", label="baseline", backbone=b, seed=s, cmd="", use_tta=0))
        jobs.append(dict(run=b0 + "#tta", trial="T11", label="test-time augmentation", backbone=b, seed=s, cmd="", use_tta=1))
        for trial, label, tag, flags, hv in T:
            run = f"s1_{b}_{tag}_s{s}"
            j = dict(run=run, trial=trial, label=label, backbone=b, seed=s, use_tta=0,
                     cmd=f"{TR} --run_name {run} {base} {flags} --seed {s}")
            (heavy if hv else jobs).append(j)
        # T9: base model with a held-out part, then last-layer retraining
        run = f"s1_{b}_t9base_s{s}"
        jobs.append(dict(run=run, trial="T9base", label="two-source model trained without the held-out part", backbone=b,
                         seed=s, use_tta=0, cmd=f"{TR} --run_name {run} {base} {two} --holdout 0.2 --seed {s}"))
        post.append(dict(run=f"s1_{b}_t9_dfr_s{s}", trial="T9", label="last-layer retraining", backbone=b, seed=s, use_tta=0,
                         cmd=f"{PY} {P}/scripts/p3_post.py dfr --base {run} --out s1_{b}_t9_dfr_s{s}"))
        grid = ",".join(f"s1_{b}_grid_lr{l:g}_wd{w:g}_s{s}" for l, w in GRID)
        post.append(dict(run=f"s1_{b}_t13_soup_s{s}", trial="T13", label="greedy model soup of the tuning grid", backbone=b,
                         seed=s, use_tta=0,
                         cmd=f"{ENV} {PY} {P}/scripts/p3_post.py soup --runs {grid} --out s1_{b}_t13_soup_s{s} --threads {{threads}}"))
        # T14 and T16 use a ViT-B (proposal); 16-thread slots
        run = f"s1_clip_t14_flyp_s{s}"
        heavy.append(dict(run=run, trial="T14a", label="CLIP ViT-B/16, FLYP-style fine-tuning", backbone="clip_vitb16", seed=s,
                          use_tta=0, cmd=f"{TR} --run_name {run} --arch clip:ViT-B-16 --loss ce5 --lr 1e-5 --wd 0.1 "
                                         f"--head_lr_mult 1 --epochs 12 --patience 4 --eval_sets valid --seed {s}"))
        post.append(dict(run=f"s1_clip_t14_wise_s{s}", trial="T14", label="CLIP ViT-B/16, FLYP + WiSE-FT", backbone="clip_vitb16",
                         seed=s, use_tta=0,
                         cmd=f"{ENV} {PY} {P}/scripts/p3_post.py wise --base {run} --out s1_clip_t14_wise_s{s} --threads {{threads}}"))
        run = f"s1_vitb_t16_lora384_s{s}"
        heavy.append(dict(run=run, trial="T16", label="LoRA ViT-B/16 at 384 px", backbone="vit_b16_lora", seed=s, use_tta=0,
                          cmd=f"{TR} --run_name {run} --arch vit_base_patch16_224.augreg2_in21k_ft_in1k --lora 8 --input raw384 "
                              f"--lr 1e-3 --wd 0.01 --head_lr_mult 1 --epochs 10 --patience 4 --eval_sets valid --save_weights 0 --seed {s}"))
    write("stage1_main", jobs)
    write("stage1_heavy", heavy)
    write("stage1_post", post)
    allj = pd.concat([pd.read_csv(f"{P}/p3/registry/stage1_{k}.tsv", sep="\t") for k in ("main", "heavy", "post")])
    allj["run"] = allj.run.str.replace("#tta", "", regex=False)
    allj.to_csv(f"{P}/p3/registry/stage1.tsv", sep="\t", index=False)


S2 = {"resnet50": (1e-4, 0.01), "effnet_b0": (3e-4, 1e-4), "swin_t": (1e-4, 0.05)}


def stage2():
    """Confirmation: baseline + selected trials on three backbones, five seeds, test sets scored."""
    two = "--train_sets aptos,ddr"
    T = [("T0", "baseline", "t0", ""), ("T12", "LP-FT", "t12_lpft", "--lpft_epochs 5"),
         ("T6", "camera reweighting, APTOS only", "t6_rw1", "--reweight 1"),
         ("T4", "fundus augmentation", "t4_fundusaug", "--aug fundus"),
         ("T10", "second source (DDR)", "t10_ddr", two),
         ("C1", "combination: LP-FT + camera reweighting (+TTA)", "c1_lpft_rw", "--lpft_epochs 5 --reweight 1")]
    jobs = []
    for s in (1, 2, 3, 4, 5):
        for b, (lr, wd) in S2.items():
            for trial, label, tag, flags in T:
                run = f"s2_{b}_{tag}_s{s}"
                cmd = (f"{TR} --run_name {run} --arch {BACKBONES[b][0]} --lr {lr} --wd {wd} {flags} --seed {s} "
                       f"--eval_sets valid,test,idrid,messidor2 --save_weights 0")
                tta = 1 if trial == "C1" else 0
                jobs.append(dict(run=run, trial=trial, label=label, backbone=b, seed=s, cmd=cmd, use_tta=tta))
                if trial == "T0":
                    jobs.append(dict(run=run, trial="T11", label="test-time augmentation", backbone=b, seed=s, cmd="", use_tta=1))
    write("stage2", jobs)


def stage3():
    """Round 2 (after the independent review). Fresh seeds; inference at run level (p3_eval2.py).
    T0 baseline (15 seeds, also forms three 5-seed ensembles per backbone), F = FOV-cropped input,
    D = second source (DDR), FD = both. Seeds 11-20 for F, D, FD."""
    two = "--train_sets aptos,ddr"
    T = [("T0", "baseline", "t0", "", range(11, 26)), ("F", "FOV-cropped input", "f_fov", "--input fov224", range(11, 21)),
         ("D", "second source (DDR)", "d_ddr", two, range(11, 21)),
         ("FD", "FOV-cropped input + DDR", "fd_fovddr", f"--input fov224 {two}", range(11, 21))]
    jobs = []
    for s in range(11, 26):
        for b, (lr, wd) in S2.items():
            for trial, label, tag, flags, seeds in T:
                if s not in seeds:
                    continue
                run = f"s3_{b}_{tag}_s{s}"
                cmd = (f"{TR} --run_name {run} --arch {BACKBONES[b][0]} --lr {lr} --wd {wd} {flags} --seed {s} "
                       f"--eval_sets valid,test,idrid,messidor2 --save_weights 0")
                jobs.append(dict(run=run, trial=trial, label=label, backbone=b, seed=s, cmd=cmd, use_tta=0))
    write("stage3", jobs)


def stage4():
    """Round 3. Part B = follow-ups asked for by the second review; part A = the proposal trials not yet confirmed with
    test data. Seeds pair with the stage3 baseline (T0) and FD runs. Part B is queued first."""
    two = "--train_sets aptos,ddr"
    ES = "--eval_sets valid,test,idrid,messidor2"
    EB, RN, ALL3 = ("effnet_b0",), ("effnet_b0", "resnet50"), ("effnet_b0", "resnet50", "swin_t")
    s10, s5 = range(11, 21), range(11, 16)
    seeds_a = {"effnet_b0": s10, "resnet50": s5}
    B = [  # trial, label, tag, flags, backbones, seeds(by backbone or range), save_weights
        ("FD512", "FOV crop + DDR at 512 px", "fd512", f"--input fov512 {two}", EB, s10),
        ("FDcrop", "crop only (no mask) + DDR", "fdcrop", f"--input crop224 {two}", RN, s10),
        ("FDcirc", "crop + circle mask (no band) + DDR", "fdcirc", f"--input fovc224 {two}", RN, s10),
        ("Fcrop", "crop only (no mask)", "fcrop", "--input crop224", RN, s10),
        ("Fcirc", "crop + circle mask (no band)", "fcirc", "--input fovc224", RN, s10),
        ("T0x2", "baseline, every image twice per epoch (step-matched)", "t0x2", "--aptos_repeat 2", RN, s10),
        ("FD25", "FOV crop + 25% of DDR", "fd25", f"--input fov224 {two} --ddr_frac 0.25", RN, s10),
        ("FD50", "FOV crop + 50% of DDR", "fd50", f"--input fov224 {two} --ddr_frac 0.5", RN, s10),
        ("FDaug", "FOV crop + DDR + fundus augmentation", "fdaug", f"--input fov224 {two} --aug fundus", RN, s10),
        ("FD", "FOV-cropped input + DDR", "fd_fovddr", f"--input fov224 {two}", ALL3, range(21, 26)),
    ]
    A = [
        ("T3", "512 px", "t3_512", "--input raw512", EB, s10),
        ("T15", "GSAM", "t15_gsam", "--opt gsam", RN, seeds_a),
        ("T5b", "DahLoss (simplified)", "t5_dah", "--loss dah", RN, seeds_a),
        ("T8a", "camera-adversarial (DANN), APTOS+DDR", "t8_dann2", f"{two} --dann 1", RN, seeds_a),
        ("T8b", "GroupDRO, APTOS+DDR", "t8_gdro2", f"{two} --gdro 1", RN, seeds_a),
        ("T7b", "balanced sampling + dCor, APTOS+DDR", "t7_bal2", f"{two} --balanced 1 --dcor 1", RN, seeds_a),
        ("T9base", "two-source model trained without the held-out part", "t9base", f"{two} --holdout 0.2", RN, seeds_a),
        ("T2", "FOV crop + histogram matching", "t2_fovhm", "--input fovhm224", RN, seeds_a),
        ("T5a", "ordinal loss", "t5_ordinal", "--loss ordinal", RN, seeds_a),
        ("T7a", "balanced sampling + dCor, APTOS only", "t7_bal1", "--balanced 1 --dcor 1", RN, seeds_a),
        ("T13b", "SWAD (weight averaging in one run)", "t13_swad", "--swad 1", RN, seeds_a),
    ]
    jobs, post = [], []
    for part, T in (("B", B), ("A", A)):
        for trial, label, tag, flags, bbs, seeds in T:
            for b in bbs:
                lr, wd = S2[b]
                for s in (seeds[b] if isinstance(seeds, dict) else seeds):
                    run = f"s4_{b}_{tag}_s{s}" if not (trial == "FD") else f"s3_{b}_{tag}_s{s}"
                    cmd = f"{TR} --run_name {run} --arch {BACKBONES[b][0]} --lr {lr} --wd {wd} {flags} --seed {s} {ES} --save_weights 0"
                    jobs.append(dict(run=run, trial=trial, label=label, backbone=b, seed=s, cmd=cmd, use_tta=0, part=part))
                    if trial == "T9base":
                        post.append(dict(run=f"s4_{b}_t9_dfr_s{s}", trial="T9", label="last-layer retraining", backbone=b, seed=s,
                                         use_tta=0, part="A", cmd=f"{PY} {P}/scripts/p3_post.py dfr --base {run} --out s4_{b}_t9_dfr_s{s}"))
    # T13a greedy soup over the tuning grid (EfficientNet-B0 only; weights kept)
    b = "effnet_b0"
    for s in s10:
        names = []
        for lr, wd in GRID:
            run = f"s4_{b}_grid_lr{lr:g}_wd{wd:g}_s{s}"; names.append(run)
            jobs.append(dict(run=run, trial="grid", label=f"grid lr={lr:g} wd={wd:g}", backbone=b, seed=s, use_tta=0, part="A",
                             cmd=f"{TR} --run_name {run} --arch {BACKBONES[b][0]} --lr {lr} --wd {wd} --seed {s} {ES}"))
        post.append(dict(run=f"s4_{b}_t13_soup_s{s}", trial="T13a", label="greedy model soup of the tuning grid", backbone=b, seed=s,
                         use_tta=0, part="A", cmd=f"{ENV} {PY} {P}/scripts/p3_post.py soup --runs {','.join(names)} "
                                                  f"--out s4_{b}_t13_soup_s{s} {ES} --threads {{threads}}"))
    # T14 / T16 on their own backbones (no paired baseline; descriptive)
    for s in s5:
        run = f"s4_clip_t14_flyp_s{s}"
        jobs.append(dict(run=run, trial="T14a", label="CLIP ViT-B/16, FLYP-style fine-tuning", backbone="clip_vitb16", seed=s, use_tta=0,
                         part="A", cmd=f"{TR} --run_name {run} --arch clip:ViT-B-16 --loss ce5 --lr 1e-5 --wd 0.1 --head_lr_mult 1 "
                                       f"--epochs 12 --patience 4 {ES} --seed {s}"))
        post.append(dict(run=f"s4_clip_t14_wise_s{s}", trial="T14", label="CLIP ViT-B/16, FLYP + WiSE-FT", backbone="clip_vitb16", seed=s,
                         use_tta=0, part="A", cmd=f"{ENV} {PY} {P}/scripts/p3_post.py wise --base {run} --out s4_clip_t14_wise_s{s} {ES} --threads {{threads}}"))
    for s in (11, 12, 13):
        run = f"s4_vitb_t16_lora384_s{s}"
        jobs.append(dict(run=run, trial="T16", label="LoRA ViT-B/16 at 384 px", backbone="vit_b16_lora", seed=s, use_tta=0, part="A",
                         cmd=f"{TR} --run_name {run} --arch vit_base_patch16_224.augreg2_in21k_ft_in1k --lora 8 --input raw384 --lr 1e-3 "
                             f"--wd 0.01 --head_lr_mult 1 --epochs 10 --patience 4 {ES} --save_weights 0 --seed {s}"))
    write("stage4", jobs)
    write("stage4_post", post)


def stage5():
    """Round 3, follow-ups asked for by the third review (2026-12-19): fresh-seed replication of crop-without-band + DDR on
    all three backbones, a step-matched control under cropping, and crop + DDR at 512 px without the band mask."""
    two = "--train_sets aptos,ddr"
    ES = "--eval_sets valid,test,idrid,messidor2"
    ALL3, RN = ("effnet_b0", "resnet50", "swin_t"), ("effnet_b0", "resnet50")
    T = [("FDcrop", "crop only (no mask) + DDR", "fdcrop", f"--input crop224 {two}", ALL3, range(21, 26)),
         ("FDcirc", "crop + circle mask (no band) + DDR", "fdcirc", f"--input fovc224 {two}", ALL3, range(21, 26)),
         ("Fcropx2", "crop only, every image twice per epoch (step-matched)", "fcropx2", "--input crop224 --aptos_repeat 2", RN, range(11, 16)),
         ("FDcrop512", "crop only (no mask) + DDR at 512 px", "fdcrop512", f"--input crop512 {two}", ("effnet_b0",), range(11, 16))]
    jobs = []
    for trial, label, tag, flags, bbs, seeds in T:
        for b in bbs:
            lr, wd = S2[b]
            for s in seeds:
                run = f"s5_{b}_{tag}_s{s}"
                cmd = f"{TR} --run_name {run} --arch {BACKBONES[b][0]} --lr {lr} --wd {wd} {flags} --seed {s} {ES} --save_weights 0"
                jobs.append(dict(run=run, trial=trial, label=label, backbone=b, seed=s, cmd=cmd, use_tta=0, part="C"))
    write("stage5", jobs)



def stage6():
    """Round 4 (p3/PLAN_external_validation.md): 2x2 factorial on fresh seeds 31-40, weights kept."""
    arms = {"T0": ("t0", "raw224", "aptos"), "Fcrop": ("fcrop", "crop224", "aptos"),
            "D": ("d", "raw224", "aptos,ddr"), "FDcrop": ("fdcrop", "crop224", "aptos,ddr")}
    jobs = []
    for block in (range(31, 36), range(36, 41)):
        for b in ("swin_t", "resnet50", "effnet_b0"):  # long jobs first within a block
            arch, lr, wd = BACKBONES[b]
            if b == "resnet50":  # tuned in Stage 1
                lr, wd = 1e-4, 1e-2
            for trial in ("FDcrop", "D", "T0", "Fcrop"):
                tag, inp, sets = arms[trial]
                for sd in block:
                    run = f"s6_{b}_{tag}_s{sd}"
                    jobs.append(dict(run=run, trial=trial, label=trial, backbone=b, seed=sd, use_tta=0, part="E",
                                     cmd=f"{TR} --run_name {run} --arch {arch} --lr {lr:g} --wd {wd:g} --input {inp} "
                                         f"--train_sets {sets} --seed {sd} --eval_sets valid,test,idrid,messidor2 "
                                         f"--full_schedule 1"))
    write("stage6", jobs)


def stage7():
    """Stage B of the Round 4 plan: Swin-T baseline grid (validation only) and 512 px crop + DDR on three backbones."""
    jobs = []
    for b in ("swin_t", "resnet50", "effnet_b0"):
        arch, lr, wd = BACKBONES[b]
        if b == "resnet50":
            lr, wd = 1e-4, 1e-2
        for sd in range(31, 36):
            run = f"s7_{b}_fdcrop512_s{sd}"
            jobs.append(dict(run=run, trial="FDcrop512", label="crop + DDR 512 px", backbone=b, seed=sd, use_tta=0, part="F",
                             cmd=f"{TR} --run_name {run} --arch {arch} --lr {lr:g} --wd {wd:g} --input crop512 "
                                 f"--train_sets aptos,ddr --seed {sd} --eval_sets valid,test,idrid,messidor2"))
    arch = BACKBONES["swin_t"][0]
    for lr in (3e-5, 1e-4, 3e-4):
        for wd in (0.01, 0.05):
            for sd in SEEDS:
                run = f"s7_swin_t_grid_lr{lr:g}_wd{wd:g}_s{sd}"
                jobs.append(dict(run=run, trial="grid", label=f"grid lr={lr:g} wd={wd:g}", backbone="swin_t", seed=sd,
                                 use_tta=0, part="G",
                                 cmd=f"{TR} --run_name {run} --arch {arch} --lr {lr:g} --wd {wd:g} --seed {sd} "
                                     f"--eval_sets valid --save_weights 0"))
    write("stage7", jobs)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
