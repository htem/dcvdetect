import dcvdetect

path = dcvdetect.fetch_cutout("bancdcvsoma000")  # a BANC soma cutout (needs Google credentials)
cutout = dcvdetect.load_cutout(path, "banc")  # EM, painted DCVs, soma mask
model = dcvdetect.load_model(name="joint_fafb_banc_v1", dataset="banc")  # downloads once
prob = model.predict(cutout["em"], voxel_size_nm=cutout["voxel_size_nm"])
score = dcvdetect.evaluate(prob, cutout["labels"], mask=cutout["mask"], thresholds=[model.threshold])
for name in ["voxel_precision", "voxel_recall", "object_precision", "object_recall"]:
    print(f"{name}: {score[name][0]:.4f}")
