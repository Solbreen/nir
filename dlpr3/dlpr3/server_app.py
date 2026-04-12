"""dlpr3: A Flower / PyTorch app."""

import torch
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from dlpr3.custom import CustomFA
#from dlpr3.customFedAvg import FedAvg


from dlpr3.task import Net, load_data

# Create ServerApp
app = ServerApp()

# Глобальные переменные для сбора метрик
train_loss_history = []
eval_loss_history = []
eval_accuracy_history = []

def extr(metrics_dict, metric_key='train_loss'):
    values = []
    for round_num in sorted(metrics_dict.keys()):
        metric_record = metrics_dict[round_num]
        if metric_key in metric_record:
            value = metric_record[metric_key]
            values.append(float(value))
        else:
            print(f"⚠️ Ключ '{metric_key}' не найден в раунде {round_num}")
            values.append(None)  # или можно использовать 0.0
    return values


def save_plots(train_loss_history, eval_loss_history, eval_accuracy_history):
    """Сохраняет графики в папку graphs"""
    graphs_dir = "graphs"
    if not os.path.exists(graphs_dir):
        os.makedirs(graphs_dir)
    
    if not train_loss_history:
        print("⚠️ Нет данных для построения графиков")
        return
    
    plt.figure(figsize=(15, 5))
    
    # График 1: Loss
    plt.subplot(1, 2, 1)
    rounds = range(1, len(train_loss_history) + 1)
    plt.plot(rounds, train_loss_history, 'bo-', label='Train Loss', linewidth=2)
    if eval_loss_history:
        plt.plot(rounds, eval_loss_history, 'ro-', label='Eval Loss', linewidth=2)
    plt.xlabel('Раунды')
    plt.ylabel('Loss')
    plt.title('Динамика Loss')
    plt.legend()
    plt.grid(True)
    
    # График 2: Accuracy
    plt.subplot(1, 2, 2)
    if eval_accuracy_history:
        plt.plot(rounds, eval_accuracy_history, 'go-', label='Eval Accuracy', linewidth=2)
        plt.xlabel('Раунды')
        plt.ylabel('Accuracy (%)')
        plt.title('Динамика Accuracy')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{graphs_dir}/training_progress.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Графики сохранены в папку: {graphs_dir}/")


def evaluate_on_test(model, testloader, device):
    """Evaluate the model on test set with comprehensive metrics."""
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    all_predictions = []
    all_labels = []
    total_loss = 0.0
    
    model.eval()
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    test_loss = total_loss / len(testloader)
    test_accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))
    
    # Calculate F1 scores
    f1_micro = f1_score(all_labels, all_predictions, average='micro')
    f1_macro = f1_score(all_labels, all_predictions, average='macro')
    f1_weighted = f1_score(all_labels, all_predictions, average='weighted')
    
    # Per-class F1 scores
    f1_per_class = f1_score(all_labels, all_predictions, average=None)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Classification report
    class_report = classification_report(all_labels, all_predictions, output_dict=True)
    
    return {
        'loss': test_loss,
        'accuracy': test_accuracy,
        'f1_micro': f1_micro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'predictions': all_predictions,
        'labels': all_labels
    }


def save_test_results(results, class_names=None):
    """Save detailed test results to file."""
    if class_names is None:
        # CIFAR-10 classes
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
    
    graphs_dir = "graphs"
    if not os.path.exists(graphs_dir):
        os.makedirs(graphs_dir)
    
    # Save results to text file
    with open(f'{graphs_dir}/test_results.txt', 'w') as f:
        f.write("📊 ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ\n")
        f.write("=" * 50 + "\n")
        f.write(f"Test Loss: {results['loss']:.4f}\n")
        f.write(f"Test Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)\n")
        f.write(f"F1 Micro: {results['f1_micro']:.4f}\n")
        f.write(f"F1 Macro: {results['f1_macro']:.4f}\n")
        f.write(f"F1 Weighted: {results['f1_weighted']:.4f}\n\n")
        
        f.write("F1 по классам:\n")
        for i, class_name in enumerate(class_names):
            f.write(f"  {class_name}: {results['f1_per_class'][i]:.4f}\n")
        
        f.write(f"\nМатрица ошибок:\n{results['confusion_matrix']}\n")
        
        # Detailed classification report
        f.write("\nДетальный отчет по классификации:\n")
        for class_name in class_names:
            if class_name in results['classification_report']:
                report = results['classification_report'][class_name]
                f.write(f"\n{class_name}:\n")
                f.write(f"  Precision: {report['precision']:.4f}\n")
                f.write(f"  Recall: {report['recall']:.4f}\n")
                f.write(f"  F1-Score: {report['f1-score']:.4f}\n")
                f.write(f"  Support: {report['support']}\n")
    
    # 1. Plot confusion matrix
    plt.figure(figsize=(12, 10))
    cm = results['confusion_matrix']
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight='bold')
    
    plt.tight_layout()
    plt.ylabel('True Label', fontweight='bold')
    plt.xlabel('Predicted Label', fontweight='bold')
    plt.savefig(f'{graphs_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Plot detailed F1 bar chart for all classes
    plt.figure(figsize=(16, 8))
    
    # F1 scores by class - основной график
    plt.subplot(1, 2, 1)
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))
    bars = plt.bar(class_names, results['f1_per_class'], color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar, value in zip(bars, results['f1_per_class']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.title('F1 Score by Class', fontsize=14, fontweight='bold')
    plt.ylabel('F1 Score', fontweight='bold')
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 3. Plot overall metrics
    plt.subplot(1, 2, 2)
    overall_metrics = ['Accuracy', 'F1 Micro', 'F1 Macro', 'F1 Weighted']
    overall_values = [
        results['accuracy'],
        results['f1_micro'],
        results['f1_macro'],
        results['f1_weighted']
    ]
    colors_overall = ['#FF9999', '#66B2FF', '#99FF99', '#FFD700']
    
    bars_overall = plt.bar(overall_metrics, overall_values, color=colors_overall, alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar, value in zip(bars_overall, overall_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Overall Metrics', fontsize=14, fontweight='bold')
    plt.ylabel('Score', fontweight='bold')
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{graphs_dir}/metrics_bar_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Plot dedicated F1 bar chart (только F1 по классам)
    plt.figure(figsize=(14, 8))
    
    # Create color gradient based on F1 scores
    f1_scores = results['f1_per_class']
    colors_f1 = plt.cm.RdYlGn(f1_scores)  # Red-Yellow-Green colormap
    
    bars = plt.bar(class_names, f1_scores, color=colors_f1, alpha=0.8, 
                  edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, value, class_name in zip(bars, f1_scores, class_names):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{value:.3f}', ha='center', va='bottom', 
                fontweight='bold', fontsize=10)
        
        # Add class name below for better readability
        plt.text(bar.get_x() + bar.get_width()/2, -0.05, class_name,
                ha='center', va='top', rotation=45, fontsize=9)
    
    # Add horizontal line for average F1
    avg_f1 = np.mean(f1_scores)
    plt.axhline(y=avg_f1, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.text(len(class_names) - 0.5, avg_f1 + 0.02, f'Average F1: {avg_f1:.3f}', 
             fontweight='bold', color='red', fontsize=12)
    
    plt.title('F1 Scores by Class (CIFAR-10)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('F1 Score', fontweight='bold', fontsize=12)
    plt.ylim(0, 1.15)
    plt.xticks([])  # Remove x-axis labels since we're putting them below bars
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add some statistics
    max_f1 = np.max(f1_scores)
    min_f1 = np.min(f1_scores)
    plt.text(0.02, 0.98, f'Max F1: {max_f1:.3f}', transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    plt.text(0.02, 0.90, f'Min F1: {min_f1:.3f}', transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(f'{graphs_dir}/f1_scores_detailed.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Plot precision, recall, F1 comparison
    plt.figure(figsize=(16, 8))
    
    # Calculate precision and recall for each class
    precision_per_class = []
    recall_per_class = []
    
    for i, class_name in enumerate(class_names):
        if class_name in results['classification_report']:
            report = results['classification_report'][class_name]
            precision_per_class.append(report['precision'])
            recall_per_class.append(report['recall'])
        else:
            precision_per_class.append(0.0)
            recall_per_class.append(0.0)
    
    # Create grouped bar chart
    x = np.arange(len(class_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(16, 8))
    bars1 = ax.bar(x - width, precision_per_class, width, label='Precision', 
                   color='lightblue', edgecolor='black', alpha=0.8)
    bars2 = ax.bar(x, recall_per_class, width, label='Recall', 
                   color='lightcoral', edgecolor='black', alpha=0.8)
    bars3 = ax.bar(x + width, f1_scores, width, label='F1-Score', 
                   color='lightgreen', edgecolor='black', alpha=0.8)
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:  # Only add label if value > 0
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', 
                       fontweight='bold', fontsize=8)
    
    ax.set_xlabel('Classes', fontweight='bold', fontsize=12)
    ax.set_ylabel('Scores', fontweight='bold', fontsize=12)
    ax.set_title('Precision, Recall and F1-Score by Class', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45)
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{graphs_dir}/precision_recall_f1_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📄 Подробные результаты сохранены в: {graphs_dir}/test_results.txt")
    print(f"📈 Матрица ошибок сохранена в: {graphs_dir}/confusion_matrix.png")
    print(f"📊 Столбчатые диаграммы сохранены в: {graphs_dir}/metrics_bar_chart.png")
    print(f"🎯 Детальный график F1 сохранен в: {graphs_dir}/f1_scores_detailed.png")
    print(f"📊 Диаграмма Precision/Recall/F1 сохранена в: {graphs_dir}/precision_recall_f1_chart.png")


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""
    os.environ["ROUND_NUM"] = "0"
    # Read run config
    fraction_train: float = context.run_config["fraction-train"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]

    # Load global model (убедитесь, что Net поддерживает 10 классов)
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize strategy
    #strategy = FedAvg(
        #fraction_train=fraction_train,
        #min_train_nodes=1,
        #min_evaluate_nodes=1,
        #min_available_nodes=1,
    #)
    strategy = CustomFA(
        fraction_train = fraction_train,
        num_of_agg_clients = 1,
        min_train_nodes=1,
        min_evaluate_nodes=1,
        min_available_nodes=1, 
    )
    
    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
    )

    # Save final model to disk
    print("\n💾 Сохраняем финальную модель...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")
    
    # Сохраняем графики обучения
    train_loss_history = extr(result.train_metrics_clientapp, 'train_loss')
    eval_loss_history = extr(result.evaluate_metrics_clientapp, 'eval_loss')
    eval_accuracy_history = extr(result.evaluate_metrics_clientapp, 'eval_acc')
    save_plots(train_loss_history, eval_loss_history, eval_accuracy_history)
    
    # 🔬 ФИНАЛЬНОЕ ТЕСТИРОВАНИЕ НА ТЕСТОВЫХ ДАННЫХ
    print("\n" + "="*60)
    print("🧪 ФИНАЛЬНОЕ ТЕСТИРОВАНИЕ НА ТЕСТОВЫХ ДАННЫХ (10 КЛАССОВ)")
    print("="*60)
    
    # Загружаем финальную модель
    final_model = Net()
    final_model.load_state_dict(state_dict)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Загружаем тестовые данные
    print("📥 Загружаем тестовые данные...")
    _, _, testloader = load_data(0, 0, True)
    
    # Проводим comprehensive тестирование
    print("🔍 Вычисляем метрики...")
    test_results = evaluate_on_test(final_model, testloader, device)
    
    # Сохраняем результаты для 10 классов CIFAR-10
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                  'dog', 'frog', 'horse', 'ship', 'truck']
    save_test_results(test_results, class_names)
    
    # Выводим основные результаты в консоль
    print("\n🎯 ОСНОВНЫЕ РЕЗУЛЬТАТЫ:")
    print(f"   Test Loss: {test_results['loss']:.4f}")
    print(f"   Test Accuracy: {test_results['accuracy']:.4f} ({test_results['accuracy']*100:.2f}%)")
    print(f"   F1 Micro: {test_results['f1_micro']:.4f}")
    print(f"   F1 Macro: {test_results['f1_macro']:.4f}")
    print(f"   F1 Weighted: {test_results['f1_weighted']:.4f}")
    
    print("\n📊 F1 по классам:")
    for i, class_name in enumerate(class_names):
        print(f"   {class_name}: {test_results['f1_per_class'][i]:.4f}")
    
    print(f"\n📈 Средний F1: {np.mean(test_results['f1_per_class']):.4f}")
    
    print("\n✅ Обучение и тестирование завершены!")
    print("📁 Все графики и результаты сохранены в папке 'graphs/'")