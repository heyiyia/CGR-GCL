class Configs(object):
        seq_len = 2000
        patch_len = 20
        dim = 256
        in_dim = 6
        num_class = 2

        batch_size_ssl = 128
        epoch_ssl = 150
        lr_ssl = 1e-4

        batch_size_ft = 128
        epoch_ft = 50 # 1% and 10%
        lr_ft = 5e-4 # 1% and 10%


        # 对于加权系数，200时取得最优结果