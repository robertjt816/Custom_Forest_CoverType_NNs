import numpy as np
import pandas as pd
import sklearn.model_selection as skms
import matplotlib.pyplot as plt

rng = np.random.default_rng(39403947)

def dataset_setup(csv_path):   
    raw_df = pd.read_csv(csv_path)

    #Randomly select the 5 classes to keep
    
    chosen_classes = rng.choice(7, size=5, replace=False)
    chosen_classes = chosen_classes + 1
    raw_df = raw_df[raw_df["Cover_Type"].isin(chosen_classes)]

    #Create new df only containing 2500 samples of the each of the chosen_classes
    cov_type_df = pd.DataFrame()
    for i in chosen_classes:
        same_class_df = raw_df[raw_df["Cover_Type"] == i]
        rng_sample = same_class_df.sample(n=2500, random_state=rng)
        cov_type_df = pd.concat([cov_type_df, rng_sample])

    #Splits dfs into inputs (x) and ground truths (y)
    x = cov_type_df.drop(columns=["Cover_Type"])
    y = cov_type_df["Cover_Type"]

    return x, y



class MLP:
    def __init__(self, n_inputs: int, n_outputs: int):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.hl_nodes = [] #Contains a list of the number of nodes in each hidden layer
        self.weights = [] 
        self.biases = []
        self.weighted_sums = [] #populated in prediction func, for use in backprop
        self.activations = [] #populated in prediction func, for use in backprop
        self.binary_masks = []

    #Creates hidden layer between inputs and outputs
    #Each subsequent call adds another hidden layer in between the previously created hidden layer and output layer
    def add_hidden_layer(self, n_nodes: int):
        
        #Creates input biases and weights if no other hidden layers exist yet
        if not self.hl_nodes:
            input_biases = np.zeros((1, n_nodes))
            input_weights = rng.standard_normal((self.n_inputs, n_nodes)) * 0.1

            #This in only done for the first layer, 
            #every layer after the first uses the previous layer's outputs as it's inputs
            self.biases.append(input_biases)
            self.weights.append(input_weights)
        else:
            #If a hidden layer already exists...
            #Overwrite the previous hidden layer's output weights (this layer's input weights) and output biases (this layer's input biases)
            self.biases[-1] = np.zeros((1, n_nodes))
            self.weights[-1] = rng.standard_normal((self.hl_nodes[-1], n_nodes)) * 0.1

        #Creates output weights and biases (may be overwritten if another layer is added)
        output_biases = np.zeros((1, self.n_outputs))
        output_weights = rng.standard_normal((n_nodes, self.n_outputs)) * 0.1

        #Appends new nodes, biases, and weights to the MLP object's lists
        self.hl_nodes.append(n_nodes)
        self.biases.append(output_biases)
        self.weights.append(output_weights)

    def print_mlp(self):
        print(f"Number of inputs: {self.n_inputs}")
        print(f"hl nodes list: {self.hl_nodes}")
        print(f"Biases list: {self.biases}")
        print(f"Weights list: {self.weights}")
        print(f"Number of outputs: {self.n_outputs}")

    def prediction(self, x, activation_funcs, dropout):
        self.weighted_sums.clear() #Clear weighted_sums list for next prediction cycle
        self.activations.clear() #Clear activations list for next prediction cycle
        self.binary_masks.clear()
        
        for layer_index, (weights, biases, activation) in enumerate(zip(self.weights, self.biases, activation_funcs)):
            self.weighted_sums.append(np.dot(x, weights)+biases) #Need each layer's weighted sum for backprop
            
            x = activation(np.dot(x, weights) + biases)

            if dropout and (layer_index < len(self.weights)-1):
                x, mask = self.dropout(x, 0.2)
                self.binary_masks.append(mask)

            self.activations.append(x) #Need each layer's activation func output for backprop

        return x, np.argmax(x, axis=1) #Outputs list of all 5 classes final activation output and the list of the indices of the highest value outputs (the class prediction)

    #x format:
    # [[0.9 0.2 0.1 0.1 0.4]
    #  [0.8 0.3 0.1 0.1 0.3]
    #  [0.9 0.2 0.3 0.1 0.5]
    #  [0.7 0.1 0.2 0.1 0.3]
    #  [0.9 0.2 0.2 0.3 0.3]]
    #np.argmax(x, axis=1) format:
    # [4 4 4 0 4]

    def backpropagate(self, input, prediction, ground_truth, n_samples, learning_rate, weight_decay):
        n_outputs = prediction.shape[1]
        n_layers = len(self.weights)

        #Initialize lists of gradients (for weights and biases)
        weight_gradients = [None] * n_layers
        bias_gradients = [None] * n_layers

        #The derivative of the loss with respect to the final prediction (dL/dyhat)
        dA = (2/n_outputs) * (prediction - ground_truth)

        #Starting from final layer and moving to first
        for layer in reversed(range(n_layers)):
            #(for dropout) Applying the same masks that were used during the prediction
            if layer < len(self.binary_masks):
                dA = (dA * self.binary_masks[layer])/0.8
            
            if layer == n_layers - 1:
                #The derivative of the loss with respect to the weighted sum - G (dL/dG)
                dG = dA*MLP.sigmoid_dv(self.weighted_sums[layer])
            else:
                dG = dA*MLP.relu_dv(self.weighted_sums[layer]) #sigmoid for final layer ^, relu for inner layers

            #input for layer is the activation function of the previous layer
            if layer == 0:
                layer_input = input
            else:
                layer_input = self.activations[layer - 1]

            #Calculate final weight and bias gradients
            weight_gradients[layer] = np.dot(layer_input.T, dG)/n_samples #Multiply layer input (dG/dw) with dG(dL/dG) to get final gradient (dL/dw)
            bias_gradients[layer] = np.sum(dG, axis=0, keepdims=True)/n_samples #Derivative of weighted sum with respect to the bias is 1, so dL/db is = dL/dG (which is averaged)

            #Weight Decay
            if weight_decay != 0:
                weight_gradients[layer] = weight_gradients[layer] + (weight_decay * self.weights[layer]) #Add the derivative of the weight decay penalty

            #Propagating the gradient from this layer to the previous layer
            if layer > 0:
                #The derivative of the loss with respect to the activations of this layer (dL/dA) = dL/dG * dG/dA (dG/dA = weights of this layer)
                dA = np.dot(dG, self.weights[layer].T)

        #Adjust weights and biases according to the gradients calculated for each layer
        for layer in range(n_layers):
            self.weights[layer] -= learning_rate * weight_gradients[layer]
            self.biases[layer] -= learning_rate * bias_gradients[layer]
                
            

    @staticmethod
    def loss(ground_truth, prediction): #Using MSE
        return np.mean((ground_truth - prediction) ** 2) #Averages across each samples' row and then across all samples


    @staticmethod
    def accuracy(ground_truth, predicted_classes):
        correct_count = 0
        for gt_val, predicted_class in zip(ground_truth, predicted_classes):
            if gt_val == predicted_class:
                correct_count += 1
        return correct_count/len(ground_truth)

    
        
    #Activation funcs
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    @staticmethod
    def relu_dv(x):
        return np.where(x > 0, 1, 0)
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    @staticmethod
    def sigmoid_dv(x):
        s = MLP.sigmoid(x)
        return s * (1 - s)

    #Deep model adjustments
    def dropout(self, activations, dropout_rate):
        mask = rng.random(activations.shape) > dropout_rate #Creates binary mask with a (1- dropout_rate) chance to be 1, else=0
        alt_activations = (activations * mask)/(1-dropout_rate)
        return alt_activations, mask

    
#Size of input values caused predictions blow up in sigmoid
#Sample prediction before standardization: [1.         1.         0.99999995 1.         1.        ]
def standardization(input_data, mean, std): #z-score normalization
    return (input_data - mean)/std

#Fitting 1d ground truth list to the 5 node output of the baseline MLP
# +Converts ground truth list to values 0-4 instead of random 5 from 1-7
def y_shaping(y, classes, n_outputs):
    adjusted_indices = np.searchsorted(classes, y) #Converts y's gt classes to 0-4 instead of random 5 from 1-7
    gt = np.zeros((len(y), n_outputs))
    row_indices = np.arange(len(y)) #Creates a list from 0 to y
    gt[row_indices, adjusted_indices] = 1
    return gt, adjusted_indices #First return val: formatted for MLP, Second return val: formatted for accuracy measure


def main():
    x, y = dataset_setup("covtype-10.csv")
    
    #train and test data split
    x_train, x_val, y_train, y_val = skms.train_test_split(x, y, test_size=0.2, shuffle=True, random_state=39403947)

    classes = np.unique(y) #Returns list of possible classes ([3, 4, 5, 6, 7] for this seed)

    y_train, y_train_indices_updated = y_shaping(y_train, classes, 5)
    y_val, y_val_indices_updated= y_shaping(y_val, classes, 5)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train = standardization(x_train, mean, std)
    x_val = standardization(x_val, mean, std)

    # baseline_mlp = MLP(10, 5)
    # baseline_mlp.add_hidden_layer(2)

    deep_mlp = MLP(10, 5)
    deep_mlp.add_hidden_layer(32)
    deep_mlp.add_hidden_layer(16)
    deep_mlp.add_hidden_layer(8)


    #Evaluation metrics
    training_loss = []
    validation_loss = []

    training_accuracy = []
    validation_accuracy = []

    #Baseline
    # for i in range(5000):
    #     #Training loop
    #     prediction, predicted_classes = baseline_mlp.prediction(x_train, [MLP.relu, MLP.sigmoid])
    #     training_loss.append(MLP.loss(y_train, prediction))
    #     training_accuracy.append(MLP.accuracy(y_train_indices_updated, predicted_classes))
    #     baseline_mlp.backpropagate(x_train, prediction, y_train, len(x_train), 0.1)

    #     #Validation loop
    #     val_prediction, val_predicted_classes = baseline_mlp.prediction(x_val, [MLP.relu, MLP.sigmoid])
    #     validation_loss.append(MLP.loss(y_val, val_prediction))
    #     validation_accuracy.append(MLP.accuracy(y_val_indices_updated, val_predicted_classes))

    # training_loss.clear()
    # validation_loss.clear()
    # training_accuracy.clear()
    # validation_accuracy.clear()

    #Deep Model
    for i in range(10000):
        #Training loop
        prediction, predicted_classes = deep_mlp.prediction(x_train, [MLP.relu, MLP.relu, MLP.relu, MLP.sigmoid], dropout=True)
        training_loss.append(MLP.loss(y_train, prediction))
        training_accuracy.append(MLP.accuracy(y_train_indices_updated, predicted_classes))
        deep_mlp.backpropagate(x_train, prediction, y_train, len(x_train), learning_rate=0.1, weight_decay=0.001)

        #Validation loop
        val_prediction, val_predicted_classes = deep_mlp.prediction(x_val, [MLP.relu, MLP.relu, MLP.relu, MLP.sigmoid], dropout=False)
        validation_loss.append(MLP.loss(y_val, val_prediction))
        validation_accuracy.append(MLP.accuracy(y_val_indices_updated, val_predicted_classes))
    
    #Loss graphing
    plt.plot(training_loss, label="Training Loss")
    plt.plot(validation_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.savefig("loss_graph.png")
    plt.show()

    #Accuracy graphing
    plt.plot(training_accuracy, label="Training Accuracy")
    plt.plot(validation_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.savefig("accuracy_graph.png")
    plt.show()

if __name__ == "__main__":
    main()

