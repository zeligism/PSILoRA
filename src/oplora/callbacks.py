from transformers import TrainerCallback


class SVDCallback(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            for module in model.modules():
                if hasattr(module, "project_back"):
                    module.project_back()