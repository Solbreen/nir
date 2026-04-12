"""dlpr3: A Flower / PyTorch app."""

from flwr.serverapp.strategy import FedAvg
from collections.abc import Callable, Iterable
from flwr.common import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MetricRecord,
    RecordDict,
    log,
)
from flwr.serverapp.strategy.strategy_utils import (
    aggregate_arrayrecords,
    aggregate_metricrecords,
    sample_nodes,
    validate_message_reply_consistency,
)

from flwr.server import Grid
from flwr.serverapp.strategy.result import Result
from flwr.serverapp.strategy.strategy_utils import log_strategy_start_info
from logging import INFO
import io
import time
import os
import json
import math
from typing import Tuple

class CustomFA(FedAvg):
    def __init__(
        self,
        fraction_train: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_train_nodes: int = 2,
        min_evaluate_nodes: int = 2,
        min_available_nodes: int = 2,
        weighted_by_key: str = "num-examples",
        arrayrecord_key: str = "arrays",
        configrecord_key: str = "config",
        train_metrics_aggr_fn: (
            Callable[[list[RecordDict], str], MetricRecord] | None
        ) = None,
        evaluate_metrics_aggr_fn: (
            Callable[[list[RecordDict], str], MetricRecord] | None
        ) = None,
        num_of_agg_clients: float = 1.0,                 # Кол-во клиентов, которое аггрегируем за раунд в соотношении от 0 до 100%. Т.е. при 0.8, если 80% клиентов ответило, а 20% еще нет, то обрубаем их.
    ) -> None:
        super().__init__(
            fraction_train = fraction_train,
            fraction_evaluate = fraction_evaluate,
            min_train_nodes = min_train_nodes,
            min_evaluate_nodes = min_evaluate_nodes,
            min_available_nodes = min_available_nodes,
            weighted_by_key = weighted_by_key,
            arrayrecord_key = arrayrecord_key,
            configrecord_key = configrecord_key,
            train_metrics_aggr_fn = (
                train_metrics_aggr_fn or aggregate_metricrecords
            ),
            evaluate_metrics_aggr_fn = (
                evaluate_metrics_aggr_fn or aggregate_metricrecords
            ),
        )

        self.num_of_agg_clients = num_of_agg_clients

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: ConfigRecord | None = None,
        evaluate_config: ConfigRecord | None = None,
        evaluate_fn: Callable[[int, ArrayRecord], MetricRecord | None] | None = None,
    ) -> Result:
        """Execute the federated learning strategy.

        Runs the complete federated learning workflow for the specified number of
        rounds, including training, evaluation, and optional centralized evaluation.

        Parameters
        ----------
        grid : Grid
            The Grid instance used to send/receive Messages from nodes executing a
            ClientApp.
        initial_arrays : ArrayRecord
            Initial model parameters (arrays) to be used for federated learning.
        num_rounds : int (default: 3)
            Number of federated learning rounds to execute.
        timeout : float (default: 3600)
            Timeout in seconds for waiting for node responses.
        train_config : ConfigRecord, optional
            Configuration to be sent to nodes during training rounds.
            If unset, an empty ConfigRecord will be used.
        evaluate_config : ConfigRecord, optional
            Configuration to be sent to nodes during evaluation rounds.
            If unset, an empty ConfigRecord will be used.
        evaluate_fn : Callable[[int, ArrayRecord], Optional[MetricRecord]], optional
            Optional function for centralized evaluation of the global model. Takes
            server round number and array record, returns a MetricRecord or None. If
            provided, will be called before the first round and after each round.
            Defaults to None.

        Returns
        -------
        Results
            Results containing final model arrays and also training metrics, evaluation
            metrics and global evaluation metrics (if provided) from all rounds.
        """
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        log_strategy_start_info(
            num_rounds, initial_arrays, train_config, evaluate_config
        )
        self.summary()
        log(INFO, "")

        # Initialize if None
        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()

        t_start = time.time()
        # Evaluate starting global parameters
        if evaluate_fn:
            res = evaluate_fn(0, initial_arrays)
            log(INFO, "Initial global evaluation results: %s", res)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res

        arrays = initial_arrays
        print("Current dir:", os.getcwd())

        cycle, aggr_num_clients = preob(self.num_of_agg_clients)
        clients_metrics = {} # Словарь для сбора метрик клиентов

        for current_round in range(1, num_rounds + 1):
            log(INFO, "")
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            if cycle:
                # -----------------------------------------------------------------
                # --- TRAINING (CLIENTAPP-SIDE) -----------------------------------
                # -----------------------------------------------------------------

                # Call strategy to configure training round
                # Send messages and wait for replies

                train_replies = list(grid.send_and_receive(
                    messages=self.configure_train(
                        current_round,
                        arrays,
                        train_config,
                        grid,
                    ),
                    timeout=timeout,
                ))
                
                # Это для тестировки контента в реплаях
                '''
                print("Количество ответов:", len(train_replies))

                for i, reply in enumerate(train_replies):
                    metrics_record = reply.content["metrics"]
                    print(f"\n=== REPLY {i} ===")
                    print("keys in content:", list(reply.content.keys()))
                    print("metrics_record:", metrics_record)
                '''
                
                # Собираем клиентские метрики
                clients_metrics[current_round] = {}
                for reply in train_replies:
                    metrics = reply.content["metrics"]
                    clients_metrics[current_round][metrics["client-id"]] = {
                        "training_time": metrics["training-time"],
                        "epochs": metrics["epochs"],
                        "size": metrics["num-examples"]
                    }

                # Aggregate train
                agg_arrays, agg_train_metrics = self.aggregate_train(
                    current_round,
                    train_replies,
                )

                # Log training metrics and append to history
                if agg_arrays is not None:
                    result.arrays = agg_arrays
                    arrays = agg_arrays
                if agg_train_metrics is not None:
                    log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_train_metrics)
                    result.train_metrics_clientapp[current_round] = agg_train_metrics

                # -----------------------------------------------------------------
                # --- EVALUATION (CLIENTAPP-SIDE) ---------------------------------
                # -----------------------------------------------------------------

                # Call strategy to configure evaluation round
                # Send messages and wait for replies
                evaluate_replies = grid.send_and_receive(
                    messages=self.configure_evaluate(
                        current_round,
                        arrays,
                        evaluate_config,
                        grid,
                    ),
                    timeout=timeout,
                )

                # Aggregate evaluate
                agg_evaluate_metrics = self.aggregate_evaluate(
                    current_round,
                    evaluate_replies,
                )

                # Log training metrics and append to history
                if agg_evaluate_metrics is not None:
                    log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_evaluate_metrics)
                    result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

                # -----------------------------------------------------------------
                # --- EVALUATION (SERVERAPP-SIDE) ---------------------------------
                # -----------------------------------------------------------------

                # Centralized evaluation
                if evaluate_fn:
                    log(INFO, "Global evaluation")
                    res = evaluate_fn(current_round, arrays)
                    log(INFO, "\t└──> MetricRecord: %s", res)
                    if res is not None:
                        result.evaluate_metrics_serverapp[current_round] = res
            else:
                # -----------------------------------------------------------------
                # --- TRAINING (CLIENTAPP-SIDE) -----------------------------------
                # -----------------------------------------------------------------

                # Call strategy to configure training round
                # Send messages and wait for replies
                
                message_ids = list(grid.push_messages(
                    messages=self.configure_train(
                        current_round,
                        arrays,
                        train_config,
                        grid,
                    ),
                ))
                
                received = set()
                train_replies = []
                target = math.ceil(len(message_ids) * aggr_num_clients)

                while len(train_replies) < target:
                    new_replies = grid.pull_messages(message_ids)

                    for reply in new_replies:
                        if reply.has_error():
                            #print("Client returned error:", reply.error)
                            continue
                        if not reply.has_content():
                            continue
                        if reply.content["metrics"]["client-id"] not in received:
                            received.add(reply.content["metrics"]["client-id"])
                            train_replies.append(reply)


                # Собираем клиентские метрики
                clients_metrics[current_round] = {}
                for reply in train_replies:
                    metrics = reply.content["metrics"]
                    clients_metrics[current_round][metrics["client-id"]] = {
                        "training_time": metrics["training-time"],
                        "epochs": metrics["epochs"],
                        "size": metrics["num-examples"]
                    }

                # Aggregate train
                agg_arrays, agg_train_metrics = self.aggregate_train(
                    current_round,
                    train_replies,
                )

                # Log training metrics and append to history
                if agg_arrays is not None:
                    result.arrays = agg_arrays
                    arrays = agg_arrays
                if agg_train_metrics is not None:
                    log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_train_metrics)
                    result.train_metrics_clientapp[current_round] = agg_train_metrics

                # -----------------------------------------------------------------
                # --- EVALUATION (CLIENTAPP-SIDE) ---------------------------------
                # -----------------------------------------------------------------

                # Call strategy to configure evaluation round
                # Send messages and wait for replies
                eval_message_ids = list(grid.push_messages(
                    messages=self.configure_evaluate(
                        current_round,
                        arrays,
                        evaluate_config,
                        grid,
                    ),
                ))

                evaluate_replies = []

                while len(evaluate_replies) < target:
                    new_replies = grid.pull_messages(eval_message_ids)

                    for reply in new_replies:
                        if reply.has_error():
                            #print("Client returned error:", reply.error)
                            continue
                        if not reply.has_content():
                            continue
                        if reply.content["metrics"]["client-id"] in received:
                            evaluate_replies.append(reply)

                # Aggregate evaluate
                agg_evaluate_metrics = self.aggregate_evaluate(
                    current_round,
                    evaluate_replies,
                )

                # Log training metrics and append to history
                if agg_evaluate_metrics is not None:
                    log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_evaluate_metrics)
                    result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

                # -----------------------------------------------------------------
                # --- EVALUATION (SERVERAPP-SIDE) ---------------------------------
                # -----------------------------------------------------------------

                # Centralized evaluation
                if evaluate_fn:
                    log(INFO, "Global evaluation")
                    res = evaluate_fn(current_round, arrays)
                    log(INFO, "\t└──> MetricRecord: %s", res)
                    if res is not None:
                        result.evaluate_metrics_serverapp[current_round] = res
        log(INFO, "")
        log(INFO, "Strategy execution finished in %.2fs", time.time() - t_start)
        log(INFO, "")
        log(INFO, "Final results:")
        log(INFO, "")
        for line in io.StringIO(str(result)):
            log(INFO, "\t%s", line.strip("\n"))
        log(INFO, "")
        print(json.dumps(clients_metrics, indent=4, ensure_ascii=False))
        return result


def preob(target: float) -> Tuple[bool, float]:
    ntarget = math.fabs(target)
    if int(ntarget) > 0:
        return True, 1.0
    return False, ntarget