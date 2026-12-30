from src.diffusion_decision_model.direct_probability.direct_probability_diffusion_decision_model import direct_probability_diffusion_decision_model
from src.datasets.confidence.mmlu.mmlu_dataset_deepSeek_r1_distill_qwen_1_5B import mmlu_dataset_deepSeek_r1_distill_qwen_1_5B
from src.datasets.dataset_config import dataset_config
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_logger import direct_probability_ddm_logger

class direct_probability_ddm_mmlu_meta_llama_Llama_3_1_8B_Instruct(direct_probability_diffusion_decision_model): 

    def __init__(self, modelname, number_of_evidence: int) -> None:
        super().__init__(modelname, number_of_evidence)
        
    def get_dataset(self) -> mmlu_dataset_deepSeek_r1_distill_qwen_1_5B:
        if self.dataset is None:
            config = dataset_config(self.modelname)
            config.set_max_test_dataset_size_per_category(10)
            self.dataset = mmlu_dataset_deepSeek_r1_distill_qwen_1_5B(config)
        return self.dataset

    def get_max_new_tokens(self) -> int:
        return 5000

    def create_logger(self, run_number) -> direct_probability_ddm_logger:
        return direct_probability_ddm_logger(log_file_name = f'logs/diffusion_decision_model/direct_probability/mmlu/{self.get_modelname_dir()}/run_{run_number}/direct_probability_diffusion_decision_model_mmlu{self.get_number_of_evidence_dir()}.csv')

for nv in [10, 20, 30, 40, 50]:
    print(f"{'*' * 100}  Number Of Evidence {nv}  {'*' * 100}")
    t = direct_probability_ddm_mmlu_meta_llama_Llama_3_1_8B_Instruct(modelname='meta-llama/Llama-3.1-8B-Instruct', number_of_evidence=nv)
    t.run(run_number=1)
    t.baseline_features_extractor(run_number=1)
    print(f"{'*' * 210}")
