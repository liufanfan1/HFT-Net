
• 你现在这个配置文件对应的是：

  FusionLiteTaskGuidedJoint

  整体是一个 两阶段融合训练 + 第二阶段任务引导联合优化 + 互蒸馏 + reliability 加权融合 的流程。

  配置文件是：

  configs/fusion_lite_task_guided_joint_msrs.yaml

  ———

  一、整体流程

  你的训练入口应该是：

  python train_lite.py -C configs/fusion_lite_task_guided_joint_msrs.yaml

  程序流程是：

  读取 YAML 配置
      ↓
  构建 FusionNetLite 融合模型
      ↓
  Stage 1：只训练融合模型
      ↓
  用 Stage 1 模型生成融合图
      ↓
  加载已有 BiSeNet 分割模型权重
      ↓
  Stage 2：融合模型 + 分割模型联合优化
      ↓
  保存最终融合模型和任务引导后的分割模型

  ———

  二、Stage 1：基础融合训练

  第一阶段调用的是：

  train_fusion(stage=0, use_seg_loss=False)

  这一阶段不使用分割损失，只训练 FusionLite 的基础融合能力。

  输入是：

  MSRS/train/vi
  MSRS/train/ir
  MSRS/train/Segmentation_labels

  虽然数据集中有 label，但第一阶段 use_seg_loss=False，所以 label 不参与任务损失。

  模型输入：

  可见光图像 vi
  红外图像 ir

  模型内部先把可见光转成 YCrCb：

  RGB visible → YCrCb

  真正送入 FusionLite 的主要是：

  visible 的 Y 通道
  infrared 图像

  第一阶段损失主要是融合损失：

  fusion_loss:
    intensity_weight: 1.0
    gradient_weight: 10.0
    ssim_weight: 1.0

  也就是：

  融合损失 = 强度损失 + 梯度损失 + SSIM 损失

  第一阶段训练完成后保存：

  model/FusionLiteTaskGuidedJoint/fusion_lite_model_1.pth

  ———

  三、Stage 1 后生成融合图

  第一阶段结束后，代码会调用：

  run_fusion(split=train, stage=1)

  因为你配置里：

  workflow:
    fusion_output_split: train

  所以会对训练集生成融合图。

  同时因为你开启了分割验证：

  validation:
    segmentation:
      enabled: true
      mode: val

  如果验证集 split 和训练 split 不一样，还会额外对 val 生成融合图。

  这一步的作用是为后续分割任务或验证准备融合结果。

  ———

  四、分割模型权重来源

  你当前配置里：

  task_guidance:
    enabled: true
    seg_model_path: model/FusionLiteTeacherPriorMutualReliability/segmentation_model_final.pth
    train_seg_model: false

  所以代码不会重新训练分割模型，而是直接加载已有的 BiSeNet 权重：

  model/FusionLiteTeacherPriorMutualReliability/segmentation_model_final.pth

  我已经看过，这个文件存在，约 50MB。

  也就是说你的第二阶段分割分支来源是：

  已有 BiSeNet 分割模型

  不是从头训练。

  ———

  五、Stage 2：任务引导联合训练

  第二阶段调用的是：

  train_fusion(stage=1, use_seg_loss=True, load_fusion_model=True)

  这一阶段会加载第一阶段的融合模型：

  fusion_lite_model_1.pth

  然后进入任务引导训练。

  你的配置中：

  seg_loss_weight: 0.01

  表示真实分割标签对融合图的任务监督权重是 0.01。

  第二阶段每个 batch 的流程大致是：

  visible + infrared
      ↓
  FusionLite 生成融合图 fused
      ↓
  fused 输入 BiSeNet 分割模型
      ↓
  BiSeNet 输出语义分割结果
      ↓
  和真实 Segmentation_labels 计算分割 loss
      ↓
  分割 loss 反向约束 FusionLite

  所以这一阶段的目标不是单纯让图像好看，而是让融合图更适合语义分割。

  ———

  六、你当前是“边分割，边优化分割模型”

  这是你配置里最关键的部分：

  task_guidance:
    joint_update_seg: true
    seg_lr: 0.00001

  mutual_distill:
    enabled: true
    joint_update_seg: true
    seg_lr: 0.00001

  代码里的逻辑是：

  只要 task_guidance.joint_update_seg 或 mutual_distill.joint_update_seg 有一个为 true
  分割模型就会参与训练更新

  你两个都设成了 true，所以当前第二阶段实际流程是：

  FusionLite 更新
  BiSeNet 分割模型也更新

  也就是说，你现在不是冻结分割教师，而是：

  融合-分割联合优化

  这更接近 TDFusion / SegMiF 那类 task-driven joint optimization 的路线。

  ———

  七、第二阶段总损失

  你当前第二阶段大致的总损失是：

  total_loss =
      fusion_loss
    + 0.01 * segmentation_loss
    + mutual_distill_loss

  其中：

  fusion_loss:
    保证融合图像本身的强度、纹理、结构质量

  segmentation_loss:
    让融合图经过 BiSeNet 后能得到正确语义分割

  mutual_distill_loss:
    让 FusionLite 的中高层语义特征靠近分割网络的语义特征

  你的互蒸馏配置是：

  mutual_distill:
    enabled: true
    weight: 0.05
    mid_weight: 0.5
    high_weight: 1.0
    use_teacher_confidence: true
    use_reliability_weight: true

  含义是：

  FusionLite 输出 semantic_mid / semantic_high
  BiSeNet 输出对应语义特征
  二者做特征对齐
  高层语义权重大于中层语义
  蒸馏权重还会结合教师置信度和 reliability 权重

  ———

  八、reliability 模块流程

  你配置中：

  model:
    reliability:
      enabled: true
      local_kernel: 31
      lum_mu: 0.5
      lum_sigma: 0.35
      lum_min_rel: 0.15
      lambda_rel: 0.05
      use_visible_reliability: true
      use_infrared_saliency: true

  这表示 FusionLite 在融合时不是简单拼接红外和可见光，而是会估计模态可靠性。

  模型内部大致是：

  visible Y 通道 + infrared
      ↓
  ReliabilityModulation
      ↓
  得到：
    R_vi：可见光可靠性
    S_ir：红外显著性
    E_vi：可见光边缘
    E_ir：红外边缘
    R_lum：亮度可靠性
    dark_score：暗光评分
      ↓
  送入 CrossModalFusion
      ↓
  动态调节可见光/红外特征贡献

  简单说就是：

  可见光可靠的地方多用可见光
  红外显著的地方多用红外
  暗光或边缘区域用 reliability 辅助判断

  ———

  九、prior_distill 当前关闭

  你配置里：

  prior_distill:
    enabled: false

  所以这一大块目前不生效。

  虽然配置里保留了：

  key_class_ids
  teacher_input
  foreground_weight
  background_weight
  boundary_weight

  但因为 enabled: false，训练时不会走 prior distillation。

  所以你的当前主流程不是 prior-guided，而是：

  task guidance + mutual distillation + reliability fusion

  ———

  十、aux_seg 当前关闭

  你配置里：

  aux_seg:
    enabled: false

  所以辅助尺度分割监督也不启用。

  虽然 FusionLite 模型内部可以输出：

  aux_half
  aux_quarter

  但当前不会用它们做辅助分割 loss。

  ———

  十一、学习率和训练轮数

  你的融合训练配置是：

  epochs: 100
  lr_start_stage1: 0.001
  lr_start_stage2: 0.0003

  也就是：

  Stage 1:
    初始学习率 0.001

  Stage 2:
    初始学习率 0.0003

  Stage 1 学习率策略：

  stage1:
    mode: exp
    decay: 0.75

  Stage 2 学习率策略：

  stage2:
    mode: late_decay
    hold_epochs: 10
    decay: 0.95
    min_lr: 0.00005

  意思是：

  Stage 2 前 10 个 epoch 保持学习率
  之后按 0.95 衰减
  最低不低于 0.00005

  分割模型如果参与联合优化，学习率是：

  seg_lr: 0.00001

  也就是比融合模型小很多，属于小步微调。

  ———

  十二、验证流程

  你开启了融合验证：

  validation:
    fusion:
      enabled: true
      split: val

  所以训练时会在 MSRS val 上验证融合损失。

  你也开启了分割验证：

  validation:
    segmentation:
      enabled: true
      mode: val

  所以还会验证分割性能，例如 loss 和 mIoU。

  验证集路径是：

  data:
    fusion:
      val:
        vi_dir: dataSet/MSRS/val/vi
        ir_dir: dataSet/MSRS/val/ir
        label_dir: dataSet/MSRS/val/Segmentation_labels

  ———

  十三、测试流程

  测试入口通常是：

  python test_lite.py -C configs/fusion_lite_task_guided_joint_msrs.yaml

  测试配置：

  testing:
    split: val
    compute_metrics: true
    fused_dir: Fusion_results/FusionLiteTaskGuidedJoint/images
    metrics_csv: Fusion_results/FusionLiteTaskGuidedJoint/metrics.csv

  测试时会：

  加载 fusion_lite_model_2.pth
      ↓
  读取 val 集 vi / ir
      ↓
  生成融合图
      ↓
  保存到 Fusion_results/FusionLiteTaskGuidedJoint/images
      ↓
  计算融合指标
      ↓
  写入 Fusion_results/FusionLiteTaskGuidedJoint/metrics.csv

  ———

  十四、最终保存的模型

  你的配置里：

  fusion_stage1_file: fusion_lite_model_1.pth
  fusion_stage2_file: fusion_lite_model_2.pth
  fusion_model_file: fusion_lite_model_2.pth
  segmentation_model_file: task_guided_segmentation_model.pth

  所以最终主要结果是：

  fusion_lite_model_1.pth
    第一阶段融合模型

  fusion_lite_model_2.pth
    第二阶段任务引导后的最终融合模型

  task_guided_segmentation_model.pth
    第二阶段联合优化后的分割分支权重

  ———

  一句话总结

  你现在这个配置的模型流程是：

  先用 MSRS 的红外/可见光训练一个基础 FusionLite；
  然后加载已有 BiSeNet 分割权重；
  第二阶段把融合图送入 BiSeNet，用真实分割标签产生任务损失；
  同时用互蒸馏对齐 FusionLite 和 BiSeNet 的语义特征；
  FusionLite 和 BiSeNet 都会被小学习率联合优化；
  最终得到一个任务引导后的融合模型 fusion_lite_model_2.pth。

  它的定位不是普通图像融合，而是：

  任务引导的红外-可见光融合与分割协同优化模型