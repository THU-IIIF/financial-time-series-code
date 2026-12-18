# 第6章正文代码清单
class MiniDeepLOB(nn.Module):
    def __init__(self, K=10, lstm_input=None):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,8,kernel_size=(1,2)), nn.ReLU(),
                                    nn.Conv2d(8,8,kernel_size=(4,1),stride=(2,1)), nn.ReLU())
        self.incep1 = nn.Conv2d(8, 4, kernel_size=(1,1))          # 1x1卷积分支
        self.incep2 = nn.Conv2d(8, 4, kernel_size=(3,1), padding=(1,0))  # 3x1卷积分支
        self.lstm = nn.LSTM(input_size=lstm_input, hidden_size=16, batch_first=True)
        self.fc = nn.Linear(16, 3)
