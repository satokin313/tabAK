
import copy
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint, load_checkpoint
from .sampler import ResumableSampler


class Trainer:
    """
    TabAKの共通学習クラス。

    言語モデル学習と分類学習の両方に対応する。

    task:
        "language_model"
        "classification"
    """

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: Optional[torch.device] = None,
        task: str = "classification",
        gradient_accumulation_steps: int = 1,
        max_grad_norm: Optional[float] = 1.0,
        scheduler=None,
        use_amp: bool = False,
    ):
        if task not in ("language_model", "classification"):
            raise ValueError(
                "taskはlanguage_modelまたはclassificationを指定してください。"
            )

        if gradient_accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_stepsは1以上にしてください。"
            )

        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.task = task

        self.gradient_accumulation_steps = (
            gradient_accumulation_steps
        )
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler

        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        self.device = torch.device(device)
        self.model.to(self.device)
        self.loss_fn.to(self.device)

        self.use_amp = use_amp and self.device.type == "cuda"

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )

        self.global_step = 0

        self.history = {
            "train_loss": [],
            "val_loss": [],
        }

    def _prepare_batch(self, batch):
        """DataLoaderから取得したデータを整理する。"""

        if isinstance(batch, dict):
            if "input_ids" not in batch:
                raise ValueError(
                    "batchにinput_idsが必要です。"
                )

            input_ids = batch["input_ids"]
            attention_mask = batch.get("attention_mask")
            labels = batch.get("labels")

        elif isinstance(batch, (tuple, list)):
            if len(batch) == 2:
                input_ids, labels = batch
                attention_mask = None

            elif len(batch) == 3:
                input_ids, attention_mask, labels = batch

            else:
                raise ValueError(
                    "Tuple形式のbatchは2要素または3要素にしてください。"
                )

        else:
            raise TypeError(
                "batchはDictionaryまたはTuple形式にしてください。"
            )

        if labels is None:
            if self.task == "language_model":
                labels = input_ids
            else:
                raise ValueError(
                    "分類学習ではlabelsが必要です。"
                )

        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)

        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        return input_ids, attention_mask, labels

    def _forward_loss(self, batch):
        """モデルの順伝播と損失計算。"""

        input_ids, attention_mask, labels = (
            self._prepare_batch(batch)
        )

        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss = self.loss_fn(logits, labels)

        return loss, input_ids.size(0)

    def _get_resumable_sampler(self, train_loader):
        """DataLoaderから再開可能なSamplerを取得する。"""

        sampler = train_loader.sampler

        if not isinstance(sampler, ResumableSampler):
            raise ValueError(
                "学習再開にはResumableSamplerが必要です。"
            )

        if train_loader.num_workers != 0:
            raise ValueError(
                "正確な学習再開にはnum_workers=0が必要です。"
            )

        return sampler

    def train_epoch(
        self,
        train_loader: DataLoader,
        on_optimizer_step=None,
    ):
        """1エポック分の学習。"""

        self.model.train()

        total_loss = 0.0
        total_samples = 0

        self.optimizer.zero_grad(set_to_none=True)

        try:
            total_batches = len(train_loader)
        except TypeError:
            raise ValueError(
                "train_loaderにはlen()で取得できる"
                "DataLoaderを指定してください。"
            )

        if total_batches == 0:
            raise ValueError("train_loaderが空です。")

        for step, batch in enumerate(train_loader):

            group_start = (
                step // self.gradient_accumulation_steps
            ) * self.gradient_accumulation_steps

            group_size = min(
                self.gradient_accumulation_steps,
                total_batches - group_start,
            )

            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=self.use_amp,
            ):
                loss, batch_size = self._forward_loss(batch)
                scaled_loss = loss / group_size

            self.scaler.scale(scaled_loss).backward()

            total_loss += loss.detach().item() * batch_size
            total_samples += batch_size

            is_accumulation_step = (
                (step + 1) % self.gradient_accumulation_steps == 0
            )

            is_last_batch = step + 1 == total_batches

            if is_accumulation_step or is_last_batch:

                self.scaler.unscale_(self.optimizer)

                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm,
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()

                self.optimizer.zero_grad(set_to_none=True)

                self.global_step += 1

                if on_optimizer_step is not None:
                    on_optimizer_step(
                        self.global_step,
                        is_last_batch,
                    )

        return total_loss / total_samples

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader):
        """検証データの損失を計算する。"""

        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        for batch in data_loader:

            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=self.use_amp,
            ):
                loss, batch_size = self._forward_loss(batch)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("評価用DataLoaderが空です。")

        return total_loss / total_samples

    def fit(
        self,
        train_loader: DataLoader,
        epochs: int,
        val_loader: Optional[DataLoader] = None,
        early_stopping_patience: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        save_steps: Optional[int] = 500,
        resume_from: Optional[str] = None,
    ):
        """
        学習を実行する。

        checkpoint_path:
            チェックポイントの保存先。

        save_steps:
            何回のoptimizer更新ごとに保存するか。
            Noneの場合はエポック終了時のみ保存する。

        resume_from:
            学習再開に使用するチェックポイント。

        学習再開にはResumableSamplerと
        DataLoader(num_workers=0)が必要。
        """

        if epochs < 1:
            raise ValueError("epochsは1以上にしてください。")

        if (
            early_stopping_patience is not None
            and early_stopping_patience < 1
        ):
            raise ValueError(
                "early_stopping_patienceは1以上にしてください。"
            )

        if save_steps is not None and save_steps < 1:
            raise ValueError("save_stepsは1以上にしてください。")

        if resume_from is not None and checkpoint_path is None:
            checkpoint_path = resume_from

        checkpoint_enabled = checkpoint_path is not None

        sampler = None
        start_epoch = 0
        resume_pending = False

        best_loss = float("inf")
        best_state = None
        patience_count = 0

        if checkpoint_enabled or resume_from is not None:
            sampler = self._get_resumable_sampler(train_loader)

        if resume_from is not None:
            checkpoint = load_checkpoint(
                path=resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                restore_rng_state=True,
                map_location=self.device,
            )

            if checkpoint.get("sampler_state") is None:
                raise ValueError(
                    "チェックポイントにsampler_stateがありません。"
                )

            sampler.load_state_dict(
                checkpoint["sampler_state"]
            )

            start_epoch = checkpoint["epoch"]
            self.global_step = checkpoint.get("step") or 0

            trainer_state = (
                checkpoint.get("metrics") or {}
            ).get("trainer_state", {})

            self.history = trainer_state.get(
                "history",
                self.history,
            )

            best_loss = trainer_state.get(
                "best_loss",
                best_loss,
            )

            patience_count = trainer_state.get(
                "patience_count",
                patience_count,
            )

            best_state = trainer_state.get("best_state")

            resume_pending = True

            print(
                f"Resumed from epoch {start_epoch}, "
                f"step {self.global_step}"
            )

        def save_training_state(epoch_to_resume):
            """学習状態をチェックポイントに保存する。"""

            if not checkpoint_enabled:
                return

            trainer_state = {
                "history": copy.deepcopy(self.history),
                "best_loss": best_loss,
                "patience_count": patience_count,
                "best_state": best_state,
            }

            save_checkpoint(
                path=checkpoint_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch_to_resume,
                step=self.global_step,
                metrics={
                    "trainer_state": trainer_state,
                },
                sampler_state=sampler.state_dict(),
                save_rng_state=True,
            )

        for epoch in range(start_epoch, epochs):

            if sampler is not None:
                if resume_pending:
                    # エポック途中の保存なら位置を維持する。
                    # エポック終了時の保存なら次の順序を作る。
                    if (
                        sampler.epoch != epoch
                        or sampler.position >= sampler.dataset_size
                    ):
                        sampler.set_epoch(epoch)

                    resume_pending = False

                else:
                    sampler.set_epoch(epoch)

            def on_optimizer_step(global_step, is_last_batch):
                if (
                    checkpoint_enabled
                    and save_steps is not None
                    and global_step % save_steps == 0
                    and not is_last_batch
                ):
                    save_training_state(epoch)

            train_loss = self.train_epoch(
                train_loader,
                on_optimizer_step=on_optimizer_step,
            )

            self.history["train_loss"].append(train_loss)

            if val_loader is not None:
                val_loss = self.evaluate(val_loader)
                self.history["val_loss"].append(val_loss)

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = copy.deepcopy(
                        self.model.state_dict()
                    )
                    patience_count = 0
                else:
                    patience_count += 1

            else:
                val_loss = None

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    if val_loss is not None:
                        self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            if val_loss is None:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Train Loss: {train_loss:.6f}"
                )
            else:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Train Loss: {train_loss:.6f} "
                    f"Val Loss: {val_loss:.6f}"
                )

            # エポック終了後は次のエポック番号を保存する。
            save_training_state(epoch + 1)

            if (
                early_stopping_patience is not None
                and val_loss is not None
                and patience_count >= early_stopping_patience
            ):
                print("Early stopping")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self.history

