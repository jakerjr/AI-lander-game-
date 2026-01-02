import pandas as pd
import numpy as np




class Train_and_Test:
    def __init__(self, input_shape: int, num_of_neurons_per_layer: list, lr: float, momentum: float, min_grad: float):
        self.input_shape = input_shape
        self.num_of_neurons_per_layer = num_of_neurons_per_layer
        self.lr = lr
        self.momentum = momentum
        self.min_grad = min_grad

        self.weights = None
        self.bias = None
        self.activations = None

        self.old_delta_weight = None
        self.old_delta_bias = None

        self.updated_weights = None
        self.updated_bias = None

    def sigmoid(self,x):
        return 1/(1 + np.exp(-x))

    def sigmoid_prime(self, x):
        return self.sigmoid(x) * (1 - self.sigmoid(x))

    def rmse(self, target, output):
        ## Make sure target and output have the same shape
        ## Assuming batch processing: shape should be (num_outputs, batch_size)
        target = np.array(target)
        output = np.array(output)
        return (np.mean((target - output) ** 2)) ** 0.5

    ## Feed forward
    def forward(self, inputs):
        a = inputs.astype(np.float32)
        last_activation = a
        self.activations = [last_activation]

        for w, b in zip(self.weights, self.bias):
            z = w @ last_activation + b 
            last_activation = self.sigmoid(z)
            self.activations.append(last_activation)
        
        return self.activations

    def backward(self, target, epoch):
        layers = len(self.weights)
        
        ## Initialize updated weights/biases and gradients
        updated_weights = [np.zeros_like(w) for w in self.weights]
        updated_bias = [np.zeros_like(b) for b in self.bias]
        if epoch == 0:
            self.old_delta_weight = [np.zeros_like(w) for w in self.weights]
            self.old_delta_bias = [np.zeros_like(b) for b in self.bias]

        total_grad_norm = 0
        last_delta = None
        
        ## Process layers in reverse order
        for i in range(layers - 1, -1, -1):
            current_activation = self.activations[i + 1]  
            prev_activation = self.activations[i]
            
            ## Calculate delta
            if last_delta is None:  # Output layer
                delta = (current_activation - target) * current_activation * (1 - current_activation)
            else:
                delta = (self.weights[i + 1].T @ last_delta) * current_activation * (1 - current_activation)

            total_grad_norm += np.linalg.norm(delta)
            
            #Compute gradients
            dW = delta @ prev_activation.T
            db = np.sum(delta, axis=1, keepdims=True)
            
            #Update weights and biases.
            updated_weights[i] = self.weights[i] - (self.lr * dW + self.momentum * self.old_delta_weight[i])
            updated_bias[i] = self.bias[i] - (self.lr * db + self.momentum * self.old_delta_bias[i])
            
            #Storing delta functions
            self.old_delta_weight[i] = dW
            self.old_delta_bias[i] = db
            
            last_delta = delta
        
        ## Update weights and biases
        self.weights = updated_weights
        self.bias = updated_bias

        should_stop = total_grad_norm < self.min_grad
        return should_stop

    def predict(self, inputs):
        activations = self.forward(inputs)
        return activations[-1]
    
    def save_weights(self, filename):
        weights_and_biases = [
                                self.weights,
                                self.bias]  
        np.save(filename, np.array(weights_and_biases, dtype=object), allow_pickle=True)
    
    def load_weights(self, filename):
        weights_and_biases = np.load(filename, allow_pickle=True)
        self.weights = weights_and_biases[0]
        self.bias = weights_and_biases[1]

    def normilize(self, training, testing):
        # Drop duplicate rows from the training dataset
        training = training.drop_duplicates()

        # Convert training and testing data to numpy arrays
        training_array = training.to_numpy()
        testing_array = testing.to_numpy()

        # Compute column-wise min and max values from the training data
        training_min = np.min(training_array, axis=0)
        training_max = np.max(training_array, axis=0)

        # Normalize training and testing datasets using Min-Max scaling
        normalized_train = (training_array - training_min) / (training_max - training_min)
        normalized_test = (testing_array - training_min) / (training_max - training_min)

        # Extract input features (x_distance, y_distance) and output labels (x_velocity, y_velocity)
        training_input = normalized_train[:, :2]
        training_output = normalized_train[:, 2:]
        test_input = normalized_test[:, :2]
        test_output = normalized_test[:, 2:]

        return training_input, training_output, test_input, test_output
    

    def train_from_csv(self, model, input_array, target_array, val_input_array, val_target_array, epochs):
        def unison_shuffled_copies(inputs, targets):
            """Shuffle inputs and targets in unison."""
            assert len(inputs) == len(targets)
            p = np.random.permutation(len(inputs))
            return [inputs[i] for i in p], [targets[i] for i in p]

        # Reshape inputs and targets
        reshape = lambda data: [np.array(row).reshape(2, 1) for row in data]
        inputs, targets = reshape(input_array), reshape(target_array)
        val_inputs, val_targets = reshape(val_input_array), reshape(val_target_array)

        # Initialize loss trackers
        training_losses = []
        validation_losses = []
        best_loss = float('inf')

        for epoch in range(epochs):
            if epoch > 0:
                inputs, targets = unison_shuffled_copies(inputs, targets)  # Shuffle data after the first epoch

            training_total_loss = 0.0
            validation_total_loss = 0.0

            # Training loop
            for input_sample, target_sample in zip(inputs, targets):
                input_sample = np.array(input_sample, dtype=np.float64)
                target_sample = np.array(target_sample, dtype=np.float64)

                # Forward pass
                activations = model.forward(input_sample)

                # Compute training loss (RMSE)
                training_loss = self.rmse(target_sample, activations[-1])
                training_total_loss += training_loss

                # Backward pass
                early_stop = model.backward(target_sample, epoch)

                if early_stop:
                    print(f"Early stopping triggered in epoch {epoch + 1}")
                    model.save_weights("best_weights.npy")
                    return model

            # Validation loop
            for val_input, val_target in zip(val_inputs, val_targets):
                val_input = np.array(val_input, dtype=np.float64)
                val_target = np.array(val_target, dtype=np.float64)

                prediction = model.predict(val_input)
                val_loss = self.rmse(val_target, prediction)
                validation_total_loss += val_loss

            # Compute average losses for the epoch
            avg_training_loss = training_total_loss / len(inputs)
            avg_validation_loss = validation_total_loss / len(val_inputs)

            training_losses.append(avg_training_loss)
            validation_losses.append(avg_validation_loss)

            print(f"Epoch {epoch + 1}/{epochs}, Training Loss: {avg_training_loss:.6f}")
            print(f"Epoch {epoch + 1}/{epochs}, Validation Loss: {avg_validation_loss:.6f}\n")

            # Save the best model if validation loss improves
            if avg_validation_loss < best_loss:
                best_loss = avg_validation_loss
                model.save_weights("best_weights.npy")

        return model
    
    ## Initialize weights and biases
    def get_weights(self):
        temp = self.input_shape
        weights, bias = [], []

        for neuron in self.num_of_neurons_per_layer: 
            min_max_value = np.sqrt(6 / (temp + neuron))
            weights.append(np.random.uniform(-min_max_value, min_max_value, (neuron, temp)).astype(np.float32))
            bias.append(np.zeros((neuron, 1), dtype=np.float32))
            temp = neuron

        self.weights, self.bias = weights, bias
    

data = pd.read_csv('1.csv')


training_data = data[:int(len(data) * 0.8)]
test_df1 = data[int(len(data) * 0.8):]

training_data.to_csv('train_1.csv', index=False)
test_df1.to_csv('test_1.csv', index=False)


training_data = pd.read_csv('train_1.csv')
test_data = pd.read_csv('test_1.csv')

num_of_neurons_per_layer = [16, 2] 
lr = 0.01
mc = 0.5
min_grad = 1e-4
epochs = 100

net = Train_and_Test(2, num_of_neurons_per_layer, lr, mc, min_grad)
net.get_weights()

training_input_data, training_output_data, test_input_data, test_output_data = net.normilize(training_data, test_data) 

net = net.train_from_csv(net, training_input_data, training_output_data, test_input_data, test_output_data, epochs)