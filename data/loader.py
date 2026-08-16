from misc.utils import torch_load


class DataLoader:
    def __init__(self, args):
        from torch_geometric.loader import DataLoader as PyGDataLoader

        self.args = args
        self.client_id = None
        self.init_k = dict(enumerate(args.norm_frc_list))
        self.pyg_loader = PyGDataLoader

    def switch(self, client_id):
        if self.client_id == client_id:
            return
        self.client_id = client_id
        self.partition = get_data(self.args, client_id)
        self.k = self.init_k[client_id]
        self.pa_loader = self.pyg_loader(
            dataset=self.partition,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=False,
        )


def get_data(args, client_id):
    filename = f"{args.dataset}_{args.mode}/{args.n_clients}/partition_{client_id}.pt"
    return [torch_load(args.data_path, filename)["client_data"]]
