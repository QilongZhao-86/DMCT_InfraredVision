# dataset settings
dataset_type = 'IRDataset'
data_root = 'data/segmif-test'
metainfo = dict(
            classes=('unlabeled', 'car', 'person', 'bike', 'curve', 
                 'car_stop', 'guardrail', 'color_cone', 'bump',
                 'unset1', 'unset2', 'unset3', 'unset4', 'unset5', 'unset6'),
            label_map={
                0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8,
                9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14
            },
            palette=[
            [0, 0, 0],         # unlabeled (黑色)
            [64, 0, 128],      # car
            [64, 64, 0],       # person
            [0, 128, 192],     # bike
            [0, 0, 192],       # curve
            [128, 128, 0],     # car_stop
            [64, 64, 128],     # guardrail
            [192, 128, 128],   # color_cone
            [192, 64, 0],      # bump
            [255, 0, 0],       # unset1 (纯红)
            [0, 255, 0],       # unset2 (纯绿)
            [0, 0, 255],       # unset3 (纯蓝)
            [255, 255, 0],     # unset4 (黄色)
            [255, 0, 255],     # unset5 (品红)
            [0, 255, 255]      # unset6 (青色)
        ],
)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(
        type='FixedNGDegrade',
        p=0.6,
        gamma_range=(0.3, 1.0),
        blend=(0.6, 0.4),
        always_include=['StripedNoise', 'DownUpSample'],
        degrade_ops=[
            'StripedNoise',
            'DownUpSample',
            'GaussianNoise',
            'GaussianBlur',
            'Posterize',
            'LessContrast',
            'LessSaturation',
            'Smoother',
        ],
        num_degrades_range=(3, 5),
    ),
    dict(
        type='RandomResize',
        scale=(512, 512),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='PackSegInputs')
]
img_ratios = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
tta_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(
        type='TestTimeAug',
        transforms=[
            [
                dict(type='Resize', scale_factor=r, keep_ratio=True)
                for r in img_ratios
            ],
            [
                dict(type='RandomFlip', prob=0., direction='horizontal'),
                dict(type='RandomFlip', prob=1., direction='horizontal')
            ], [dict(type='LoadAnnotations')], [dict(type='PackSegInputs')]
        ])
]
# train_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='LoadAnnotations', reduce_zero_label=False),
#     dict(
#         type='RandomResize',
#         scale=(512, 512), 
#         ratio_range=(0.5, 2.0),
#         keep_ratio=True),

#     dict(type='RandomFlip', prob=0.5, direction='horizontal'),
#     dict(
#         type='PhotoMetricDistortion',
#         brightness_delta=32,    
#         contrast_range=(0.5, 1.5), 
#         saturation_range=(1.0, 1.0),
#         hue_delta=18),              

#     dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.99),

#     dict(type='PackSegInputs')
# ]

# test_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='Resize', scale=(512, 512), keep_ratio=False),
#     dict(type='LoadAnnotations', reduce_zero_label=False),
#     dict(type='PackSegInputs')
# ]
train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='img_dir/train', seg_map_path='ann_dir/train'),
        metainfo=metainfo,
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        metainfo=metainfo,
        pipeline=test_pipeline))
test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator
