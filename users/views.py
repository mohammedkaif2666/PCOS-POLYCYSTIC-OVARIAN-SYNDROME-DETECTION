from django.shortcuts import render, HttpResponse
from django.contrib import messages
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.core.files.storage import FileSystemStorage


# Create your views here.
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginname')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(
                loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHome.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):
    return render(request, 'users/UserHome.html', {})




def modelTraing(request):
    import os
    from django.conf import settings
    import tensorflow as tf
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
    from tensorflow.keras import Sequential
    from tensorflow.keras.losses import CategoricalCrossentropy
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    directory = os.path.join(settings.MEDIA_ROOT, 'data', 'train')
    print('---------------')
    print(directory)

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=None,
        color_mode="rgb",
        batch_size=32,
        image_size=(224, 224),
        shuffle=True,
        seed=24,
        validation_split=None,
        subset=None,
        interpolation="bilinear",
        follow_links=True,
        crop_to_aspect_ratio=False,
    )

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 10))
    class_names = train_ds.class_names
    for images, labels in train_ds.take(2):
        for i in range(32):
            ax = plt.subplot(6, 6, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(class_names[int(labels[i])])
            plt.axis("off")
    plt.show()
    # create generator
    datagen = ImageDataGenerator(rescale=1./255,
                                 shear_range=0.2,
                                 zoom_range=0.2,
                                 horizontal_flip=True,
                                 vertical_flip=True,
                                 rotation_range=30,
                                 validation_split=0.3,
                                 fill_mode='nearest'
                                 )
    # prepare an iterators for each dataset
    train_it = datagen.flow_from_directory(directory,
                                           class_mode='categorical',
                                           classes=['infected', 'notinfected'],
                                           target_size=(224, 224),
                                           batch_size=100,
                                           subset='training',
                                           seed=24)
    # prepare an iterators for each dataset
    val_it = datagen.flow_from_directory(directory,
                                         class_mode='categorical',
                                         classes=['infected', 'notinfected'],
                                         target_size=(224, 224),
                                         batch_size=100,
                                         subset='validation',
                                         seed=24)

    batchX, batchy = train_it.next()
    print('Batch shape=%s, min=%.3f, max=%.3f' %
          (batchy.shape, batchy.min(), batchy.max()))
    print('Batch shape=%s, min=%.3f, max=%.3f' %
          (batchX.shape, batchX.min(), batchX.max()))

    model2 = Sequential()
    model2.add(Conv2D(12, (6, 6), padding='valid',
               activation='relu', input_shape=(224, 224, 3)))
    model2.add(MaxPooling2D(pool_size=(6, 6)))
    model2.add(Conv2D(15, (5, 5), padding='valid', activation='relu'))
    model2.add(MaxPooling2D(pool_size=(5, 5)))
    model2.add(Conv2D(10, (3, 3), padding='valid', activation='relu'))
    # model2.add(Conv2D(256, (5,5),padding='valid',activation='relu'))
    model2.add(MaxPooling2D(pool_size=(3, 3)))
    model2.add(Flatten())
    # model2.add(Dense(128,activation='relu'))
    # model2.add(Dense(64,activation='relu'))
    model2.add(Dense(2, activation='softmax'))

    model2.compile(
        optimizer='adam',
        loss=CategoricalCrossentropy(),
        metrics=['accuracy'])
    history = model2.fit(train_it, validation_data=val_it, epochs=10)
    model2.save('pcos_model.h5')

    import matplotlib.pyplot as plt
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.show()
    plt.plot(history.history['accuracy'])
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.show()
    loss = history.history['loss'][-1]
    accuracy = history.history['accuracy'][-1]

    return render(request, 'users/modelresults.html', {'loss': loss, 'accuracy': accuracy})


def UserImageTest(request):
    if request.method == 'POST':
        myfile = request.FILES['file']
        fs = FileSystemStorage()
        filename = fs.save(myfile.name, myfile)
        uploaded_file_url = fs.url(filename)
        from .utility import pcos_predictions
        # result = weaponr_predictions.start_prediction(filename)
        result = pcos_predictions.new_prediction(filename)
        print('Result:', result)
        return render(request, "users/test_form.html", {"result": result, "path": uploaded_file_url})
    else:
        return render(request, "users/test_form.html", {})
