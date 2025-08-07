from flask import Flask, request,jsonify
from aiModel import AiModel

app = Flask("jwdai")
aiModel = AiModel()
aiModel.initFace()
aiModel.initCar()


@app.route('/ai/getFace', methods=['POST'])
def getFace():
    request_data = request.json
    faceInfo = aiModel.getFaceData(request_data['url'])
    return {"faceInfo": faceInfo}


@app.route('/ai/compareFace', methods=['POST'])
def compareFaceData():
    request_data = request.json
    similar = aiModel.compareFace(request_data['emb1'], request_data['emb2'])
    return {"similar": similar}


@app.route('/ai/getLisensePlate', methods=['POST'])
def getLisensePlate():
    request_data = request.json
    number = aiModel.licensePlateRecognition(request_data['url'])
    return jsonify(number)


# if __name__ == '__main__':
#     app.config['JSON_AS_ASCII'] = False
#     app.run(host='0.0.0.0', port=10090, debug=True)
app.run(host='0.0.0.0', port=10090, debug=True)