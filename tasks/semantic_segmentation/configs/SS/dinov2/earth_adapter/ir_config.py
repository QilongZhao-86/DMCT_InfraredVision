_base_ = [
    "../../../_base_/SS_dataset/segmif.py",
    "../../../_base_/default_runtime.py",
    "../../../_base_/models/dinov2_mask2former.py"
]

model = dict(
    type='EncoderDecoder',
    backbone=dict(
        type='HL_Adapter_DinoVisionTransformer', 
        moe_adapter_type='hl_fft_token_adapter',   
        adapter_config=dict(
            in_channels=1024,      # DINOv2-Large固定为1024，Base为768，Small为384
            hidden_dim=64,         # 你代码中的 hidden_dim，建议 64 或 128
            hl_channels=64,        # 你代码中的高低频输入维度
            num_heads_t=4,         # 时间/频率注意力头数
            num_heads_s=4,         # 空间注意力头数
        ),
        hl_config=dict(
            # channels=3, 
            # out_channels=64,
            # radius=2, 
            # sizes=(32,32)
            channels=1024,
            hl_channels=64,
            cutoff_ratio=0.2
        )
    ),
    decode_head=dict(
        num_classes=15,
        loss_cls=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=2.0,
            class_weight=[1.0] * 15 + [0.1], 
        )
        
    ),
    test_cfg=dict(mode='whole') 
)

embed_multi = dict(lr_mult=1.0, decay_mult=0.0)
optim_wrapper = dict(
    type='OptimWrapper', #Amp
    constructor="PEFTOptimWrapperConstructor",
    optimizer=dict(
        type="AdamW", 
        lr=0.0001,
        weight_decay=0.05, 
        eps=1e-8, 
        betas=(0.9, 0.999)
    ),
    # clip_grad=dict(max_norm=0.01, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            "norm": dict(decay_mult=0.0),
            "query_embed": embed_multi,
            "level_embed": embed_multi,
        },
        norm_decay_mult=0.0,
    ),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500), 
    dict(type="PolyLR", eta_min=0, power=0.9, begin=1500, end=40000, by_epoch=False)
]

train_cfg = dict(type="IterBasedTrainLoop", max_iters=40000, val_interval=2000)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50, log_metric_by_epoch=False),
    checkpoint=dict(
        type='CheckpointHook', 
        by_epoch=False, 
        interval=4000, 
        max_keep_ckpts=2, 
        save_best='mIoU'
    ),
    visualization=dict(type="SegVisualizationHook", draw=True, interval=1), 
)

exp_name = 'segmif_adapter_new_ng_3.10'
work_dir = f'./work_dirs/{exp_name}'
randomness = dict(seed=0)