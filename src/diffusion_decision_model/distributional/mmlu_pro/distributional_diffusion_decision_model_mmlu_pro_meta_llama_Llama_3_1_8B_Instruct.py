from src.diffusion_decision_model.distributional.distributional_diffusion_decision_model import distributional_diffusion_decision_model
from src.logger.diffusion_decision_model.distributional.distributional_ddm_logger import distributional_ddm_logger
from src.datasets.confidence.mmlu_pro.mmlu_pro_dataset_meta_llama_Llama_3_1_8B_Instruct import mmlu_pro_dataset_meta_llama_Llama_3_1_8B_Instruct
from src.datasets.dataset_config import dataset_config

class distributional_diffusion_decision_model_mmlu_pro_meta_llama_Llama_3_1_8B_Instruct(distributional_diffusion_decision_model): 

    def __init__(self, modelname, number_of_evidence: int) -> None:
        super().__init__(modelname, number_of_evidence)
        

    def get_dataset(self) -> mmlu_pro_dataset_meta_llama_Llama_3_1_8B_Instruct:
        if self.dataset is None:
            config = dataset_config(self.modelname)
            config.set_max_test_dataset_size_per_category(40)
            self.dataset = mmlu_pro_dataset_meta_llama_Llama_3_1_8B_Instruct(config)
        return self.dataset

    def get_max_new_tokens(self) -> int:
        return 5000

    def create_logger(self, run_number) -> distributional_ddm_logger:
        return distributional_ddm_logger(log_file_name = f'logs/diffusion_decision_model/distributional/mmlu_pro/{self.get_modelname_dir()}/run_{run_number}/distributional_diffusion_decision_model_mmlu_pro{self.get_number_of_evidence_dir()}.csv')


for nv in [5]:
    print(f"{'*' * 100}  Number Of Evidence {nv}  {'*' * 100}")
    t = distributional_diffusion_decision_model_mmlu_pro_meta_llama_Llama_3_1_8B_Instruct(modelname='/home/hr_akbari/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659', number_of_evidence=nv)
    t.run(from_run_number=1, to_run_number=2)
    t.baseline_features_extractor(from_run_number=1, to_run_number=2)
    print(f"{'*' * 210}")

