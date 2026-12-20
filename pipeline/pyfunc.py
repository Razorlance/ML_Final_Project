import asyncio
import os
from pathlib import Path

import mlflow.pyfunc

from .io import digest, read_json


class LunarBellModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from app.contract import Decision

        self.manifest = read_json(Path(context.artifacts["manifest"]))
        schema = read_json(Path(context.artifacts["schema"]))
        if digest(schema) != digest(Decision.model_json_schema()):
            raise ValueError("Bundled decision schema does not match the implementation")

    def predict(self, context, model_input, params=None):
        from app.contract import Ask
        from app.model import LocalModel

        rows = model_input.to_dict(orient="records") if hasattr(model_input, "to_dict") else model_input
        if isinstance(rows, dict):
            rows = [rows]
        model = LocalModel(os.getenv("MODEL_BASE_URL", "http://127.0.0.1:8080"), float(os.getenv("MODEL_TIMEOUT_S", "90")))

        async def predict_all():
            if not await model.ready(self.manifest):
                raise RuntimeError("Model backend is not ready with the bundled alias")
            results = []
            for row in rows:
                request = Ask.model_validate(row)
                answer = await model.infer(request, self.manifest)
                if set(answer.rule_ids) - {rule.id for rule in request.rules}:
                    raise ValueError("Invalid rule reference")
                results.append(answer.model_dump(mode="json"))
            return results

        return asyncio.run(predict_all())
