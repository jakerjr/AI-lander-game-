import numpy as np
import pandas as pd
from Predict import Train_and_Test

def MinMax(data):
    data = data.drop_duplicates()
    training_array = data.to_numpy()

    min_training = np.min(training_array[:,:], axis= 0) ##The minimum values in each column
    max_training = np.max(training_array[:,:], axis= 0 ) ##The maximum values in each column

    return min_training, max_training

def normilize(test_data, min_train, max_train):
    test_array = test_data.to_numpy()
    testNorm = (test_array - min_train) / (max_train - min_train)
    x_distance_test = testNorm[:,0]
    y_distance_test = testNorm[:,1]
    test_input_array = np.column_stack((x_distance_test, y_distance_test)) 
    input_data_test = [np.array(row).reshape(2, 1) for row in test_input_array]

    return input_data_test

def denormalize(normalized_data, trainingMin, trainingMax):
    # Reverse the normalization formula
    return normalized_data * (trainingMax - trainingMin) + trainingMin

class NeuralNetHolder:

    def __init__(self):
        super().__init__()
        self.data = pd.read_csv('train_1.csv')
        self.min_train, self.max_train = MinMax(self.data[:int(len(self.data) * 0.8)])

        self.num_of_neurons_per_layer = [16, 2] 
        self.lr = 0.01
        self.mc = 0.9
        self.min_grad = 1e-4
        self.epochs = 100
        self.model = Train_and_Test(2, self.num_of_neurons_per_layer, self.lr, self.mc, self.min_grad)
        self.model.load_weights('best_weights.npy')

        self.stored_x_velocity = 0
        self.stored_y_velocity = 0

    
    def predict(self, input_row): 
        ## Input_row is a string of two values, like 1,2

        ## Process input row and predict X_Velocity and Y_Velocity
        split_str = input_row.split(",")
        input_data = pd.DataFrame({"col1": [float(split_str[0])], "col2": [float(split_str[1])], 
                                     "col3": [float(0)], "col4": [float(0)]})
        
        # Scale the input data using the training data scaling parameters
        input_data_test = normilize(input_data, self.min_train, self.max_train)
        
        # Perform prediction
        output_activations = self.model.predict(input_data_test[0])
        
        # Convert to numpy array and denormalize
        output_activations = np.array(output_activations)
        output_activations = output_activations.flatten()
        output_activations = np.concatenate(([0, 0], output_activations))
        output_activations = denormalize(output_activations, self.min_train, self.max_train)
        
        # Return the predicted X_Velocity and Y_Velocity
        x_velocity = output_activations[2]
        y_velocity = output_activations[3]

        if self.stored_x_velocity != x_velocity and self.stored_y_velocity != y_velocity:
            self.stored_x_velocity = x_velocity
            self.stored_y_velocity = y_velocity
            print("\n")
            print(input_row, x_velocity, y_velocity)
            print("\n")
        
        return  y_velocity, x_velocity
