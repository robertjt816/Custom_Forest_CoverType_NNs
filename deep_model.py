import numpy as np
import sklearn.model_selection as skms
import sklearn.preprocessing as skpp
import sklearn.metrics as skm
import matplotlib.pyplot as plt
from mlp import MLP
from data_setup import dataset_setup, y_shaping, standardization




def main():
    x, y = dataset_setup("covtype-10.csv")
    
    #train, validation, and test data split
    x_train_val, x_test, y_train_val, y_test = skms.train_test_split(x, y, test_size=0.10, shuffle=True, random_state=39403947)
    x_train, x_val, y_train, y_val = skms.train_test_split(x_train_val, y_train_val, test_size=0.10, shuffle=True, random_state=39403947)

    classes = np.unique(y) #Returns list of possible classes ([3, 4, 5, 6, 7] for this seed)

    y_train, y_train_indices_updated = y_shaping(y_train, classes, 5)
    y_val, y_val_indices_updated= y_shaping(y_val, classes, 5)
    y_test, y_test_indices_updated = y_shaping(y_test, classes, 5)


    scaler = skpp.StandardScaler()
    scaler.fit(x_train)
    #Standardize input values
    x_train = scaler.transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    deep_mlp = MLP(10, 5)
    deep_mlp.add_hidden_layer(32)
    deep_mlp.add_hidden_layer(16)
    deep_mlp.add_hidden_layer(8)


    #Evaluation metrics
    training_loss = []
    validation_loss = []
 
    training_accuracy = []
    validation_accuracy = []

    #Stopping criteria vars
    max_no_improvement = 500
    epochs_no_improvement = 0
    minimum_epochs = 5000 #Allows for model to get over plateau ranging from 1000 to 4000 epochs 

    #Deep Model
    for i in range(20000):
        #Training loop
        prediction, predicted_classes = deep_mlp.prediction(x_train, [MLP.relu, MLP.relu, MLP.relu, MLP.sigmoid], dropout=True)
        training_loss.append(MLP.loss(y_train, prediction))
        training_accuracy.append(MLP.accuracy(y_train_indices_updated, predicted_classes))
        deep_mlp.backpropagate(x_train, prediction, y_train, len(x_train), learning_rate=0.1, weight_decay=0.001)

        #Validation loop
        val_prediction, val_predicted_classes = deep_mlp.prediction(x_val, [MLP.relu, MLP.relu, MLP.relu, MLP.sigmoid], dropout=False)
        validation_loss.append(MLP.loss(y_val, val_prediction))
        validation_accuracy.append(MLP.accuracy(y_val_indices_updated, val_predicted_classes))

        # #Stopping Criteria
        val_loss = validation_loss[-1]
        if i == 0:
            best_val_loss = val_loss
        elif val_loss < best_val_loss - 0.001:
            best_val_loss = val_loss
            epochs_no_improvement = 0
        else:
            epochs_no_improvement += 1

        if epochs_no_improvement >= max_no_improvement and i >= minimum_epochs:
            print(f"Early stop triggered on epoch {i}")
            break

    test_prediction, test_predicted_classes = deep_mlp.prediction(x_test, [MLP.relu, MLP.relu, MLP.relu, MLP.sigmoid], dropout=False)
    test_loss = MLP.loss(y_test, test_prediction)
    test_accuracy = MLP.accuracy(y_test_indices_updated, test_predicted_classes)

    

    #Loss graphing
    plt.plot(training_loss, label="Training Loss")
    plt.plot(validation_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.savefig("deep_loss_graph.png")
    plt.show()

    #Accuracy graphing
    plt.plot(training_accuracy, label="Training Accuracy")
    plt.plot(validation_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.savefig("deep_accuracy_graph.png")
    plt.show()

    #Final test set results
    print(f"Test loss: {test_loss:.3f}")
    print(f"Test accuracy: {test_accuracy:.3f}")

    print(skm.confusion_matrix(y_test_indices_updated, test_predicted_classes))

if __name__ == "__main__":
    main()

