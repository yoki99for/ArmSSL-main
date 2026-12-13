# coding=utf8

from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet18

# Model_DownStream
class Model_DownStream(nn.Module):
    def __init__(self, feature_dim=43):
        super(Model_DownStream, self).__init__()

        self.f = []
        for name, module in resnet18().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        # encoder
        self.f = nn.Sequential(*self.f)
        
        # projection head
        # nn.Linear(512, 512, bias=False), nn.BatchNorm1d(512),nn.ReLU(inplace=True),nn.Linear(512, 512, bias=False), nn.BatchNorm1d(512),nn.ReLU(inplace=True), nn.Linear(512, feature_dim, bias=True))
        
        # self.g = nn.Sequential(nn.Linear(512, 256),
        #                        nn.ReLU(),
        #                        nn.Linear(256, feature_dim))

        self.g = nn.Sequential(nn.Linear(512, feature_dim))   

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.g(feature)
        return out

class Model_DownStream_SimCLR(nn.Module):

    def __init__(self, feature_dim=43):
        super(Model_DownStream_SimCLR, self).__init__()

        self.f = []
        for name, module in resnet18().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        # encoder
        self.f = nn.Sequential(*self.f)

        # classifier
        # self.g = nn.Sequential(nn.Linear(512, feature_dim, bias=True))
        self.g = nn.Sequential(nn.Linear(512, 256, bias=True),
                               nn.ReLU(),
                               nn.Linear(256, feature_dim, bias=True))

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.g(feature)
        return out


class Model_DownStream_Moco(nn.Module):
    def __init__(self, feature_dim=43):
        super(Model_DownStream_Moco, self).__init__()

        self.f = []
        for name, module in resnet18().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        # encoder
        self.f = nn.Sequential(*self.f)
        # projection head
        # nn.Linear(512, 512, bias=False), nn.BatchNorm1d(512),nn.ReLU(inplace=True),nn.Linear(512, 512, bias=False), nn.BatchNorm1d(512),nn.ReLU(inplace=True), nn.Linear(512, feature_dim, bias=True))

        # classifier
        # self.g = nn.Sequential(nn.Linear(512, feature_dim, bias=True))
        self.g = nn.Sequential(nn.Linear(512, 256, bias=True),
                               nn.ReLU(),
                               nn.Linear(256, feature_dim, bias=True))

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.g(feature)
        return out

class Model_DownStream_Byol(nn.Module):

    def __init__(self, feature_dim=43):
        super(Model_DownStream_Byol, self).__init__()

        f = []
        for name, module in resnet18().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if not isinstance(module, nn.Linear): # and not isinstance(module, nn.MaxPool2d):
                f.append(module)
        # f = resnet18()
        # f = list(f.children())[:-1]

        # encoder
        self.f = nn.Sequential(*f)
        
        self.g = nn.Sequential(nn.Linear(512, 256),
                                   nn.LeakyReLU(),
                                   nn.Linear(256, feature_dim))

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.g(feature)
        return out


class ResNet18WithClassifier(nn.Module):
    def __init__(self, feature_dim=128, num_classes=10):
        super(ResNet18WithClassifier, self).__init__()


        self.f = []
        for name, module in resnet18().named_children():
            if name == 'conv1':
                module = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        self.f = nn.Sequential(*self.f)  


        self.g = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, feature_dim, bias=True)
        ) 

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),  
            nn.ReLU(inplace=True),  
            nn.Linear(256, num_classes)  
        )

    def forward(self, x, return_features=False):
  
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1) 

    
        out = self.g(feature)
        normalized_feature = F.normalize(feature, dim=-1)  
        normalized_out = F.normalize(out, dim=-1)  

   
        logits = self.classifier(feature)  

        if return_features:
            return logits, normalized_feature, normalized_out
        else:
            return logits