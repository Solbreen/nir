"""dlpr3: A Flower / PyTorch app."""

import torch
import os
import json
import time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.common import log
from logging import INFO
from dlpr3.task import Net, load_data
from dlpr3.task import test as test_fn
from dlpr3.task import train as train_fn
from dlpr3.task import uz
from huggingface_hub import login

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""
    start_time = time.time()
    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_r = msg.content["config"]["server-round"]
    #print("Тренируем раунд: ", num_r)
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    trainloader, _, _ = load_data(partition_id, 5)
    _, _, test = load_data(partition_id, 5, True)
    num_e = 0
    if partition_id == 0:
        num_e = 2
    elif partition_id == 1:
        num_e = 1
    elif partition_id == 2:
        num_e = 1
    elif partition_id == 3:
        num_e = 1
    elif partition_id == 4:
        num_e = 1

    f1 = 0
    if partition_id == 25:
        f1 = uz(
            model,
            test, 
            device,
        )
        print("\tЭто раунд: ", num_r,", f1: ", f1)
    # Call the training function
    num_e = int(context.run_config["local-epochs"])
    print("num_e ", num_e)
    train_loss = train_fn(
        model,
        trainloader,
        num_e, 
        msg.content["config"]["lr"],
        device,
    )
    end_time = time.time()
    training_time = end_time - start_time
    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
        "training-time": training_time,
        "client-id": partition_id, 
        "epochs": num_e,
    }

    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""
    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    #print(device)
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    #num_r = int(msg.content["server_round"])
    num_r = msg.content["config"]["server-round"]
    #print("Валидируем: ", num_r)
    _, valloader, _ = load_data(partition_id, num_partitions)

    # Call the evaluation function
    eval_loss, eval_acc, f1 = test_fn(
        model,
        valloader,
        device,
    )
    print("\tЭто клиент: ", partition_id, ", раунд: ", num_r, ", accuracy: ", eval_acc, ", f1: ", f1)
    # Construct and return reply Message
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
        "client-id": partition_id,
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
