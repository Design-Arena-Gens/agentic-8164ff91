import { useState, useRef, useEffect } from 'react';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import '@tensorflow/tfjs';
import { useDropzone } from 'react-dropzone';
import { Upload, Download, Loader2, Image as ImageIcon, Video } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Alert, AlertDescription } from '@/components/ui/alert';
import Pica from 'pica';

interface DetectedItem {
  class: string;
  score: number;
  bbox: number[];
}

function App() {
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);
  const [enhancedImage, setEnhancedImage] = useState<string | null>(null);
  const [detectedItems, setDetectedItems] = useState<DetectedItem[]>([]);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isGeneratingVideo, setIsGeneratingVideo] = useState(false);
  const [model, setModel] = useState<cocoSsd.ObjectDetection | null>(null);
  const [status, setStatus] = useState<string>('');
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const loadModel = async () => {
      setStatus('Chargement du modèle IA...');
      try {
        const loadedModel = await cocoSsd.load();
        setModel(loadedModel);
        setStatus('Modèle IA prêt');
      } catch (error) {
        console.error('Error loading model:', error);
        setStatus('Erreur lors du chargement du modèle');
      }
    };
    loadModel();
  }, []);

  const onDrop = async (acceptedFiles: File[]) => {
    if (acceptedFiles.length === 0) return;
    
    const file = acceptedFiles[0];
    const reader = new FileReader();
    
    reader.onload = async (e) => {
      const imageUrl = e.target?.result as string;
      setUploadedImage(imageUrl);
      setEnhancedImage(null);
      setDetectedItems([]);
      setVideoUrl(null);
      
      await processImage(imageUrl);
    };
    
    reader.readAsDataURL(file);
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg', '.webp']
    },
    multiple: false
  });

  const enhanceImage = async (imageUrl: string): Promise<string> => {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = async () => {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          resolve(imageUrl);
          return;
        }

        const scaleFactor = 2;
        canvas.width = img.width * scaleFactor;
        canvas.height = img.height * scaleFactor;

        const pica = Pica();
        const sourceCanvas = document.createElement('canvas');
        sourceCanvas.width = img.width;
        sourceCanvas.height = img.height;
        const sourceCtx = sourceCanvas.getContext('2d');
        sourceCtx?.drawImage(img, 0, 0);

        try {
          await pica.resize(sourceCanvas, canvas, {
            quality: 3,
            unsharpAmount: 80,
            unsharpRadius: 0.6,
            unsharpThreshold: 2
          });

          const enhancedCtx = canvas.getContext('2d');
          if (enhancedCtx) {
            const imageData = enhancedCtx.getImageData(0, 0, canvas.width, canvas.height);
            const data = imageData.data;

            for (let i = 0; i < data.length; i += 4) {
              data[i] = Math.min(255, data[i] * 1.1);
              data[i + 1] = Math.min(255, data[i + 1] * 1.1);
              data[i + 2] = Math.min(255, data[i + 2] * 1.1);
            }

            enhancedCtx.putImageData(imageData, 0, 0);
          }

          resolve(canvas.toDataURL('image/png'));
        } catch (error) {
          console.error('Enhancement error:', error);
          resolve(imageUrl);
        }
      };
      img.src = imageUrl;
    });
  };

  const detectClothing = async (imageUrl: string): Promise<DetectedItem[]> => {
    if (!model) return [];

    return new Promise((resolve) => {
      const img = new Image();
      img.onload = async () => {
        try {
          const predictions = await model.detect(img);
          
          const clothingCategories = [
            'person', 'backpack', 'umbrella', 'handbag', 'tie', 
            'suitcase', 'skis', 'snowboard', 'sports ball', 'kite',
            'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
            'tennis racket'
          ];
          
          const clothingItems = predictions.filter(pred => 
            clothingCategories.includes(pred.class)
          ).map(pred => ({
            class: pred.class,
            score: pred.score,
            bbox: pred.bbox
          }));

          resolve(clothingItems);
        } catch (error) {
          console.error('Detection error:', error);
          resolve([]);
        }
      };
      img.src = imageUrl;
    });
  };

  const processImage = async (imageUrl: string) => {
    setIsProcessing(true);
    setStatus('Amélioration de l\'image...');

    try {
      const enhanced = await enhanceImage(imageUrl);
      setEnhancedImage(enhanced);
      setStatus('Détection des vêtements...');

      const items = await detectClothing(enhanced);
      setDetectedItems(items);
      setStatus('Traitement terminé');
    } catch (error) {
      console.error('Processing error:', error);
      setStatus('Erreur lors du traitement');
    } finally {
      setIsProcessing(false);
    }
  };

  const generateUGCVideo = async () => {
    if (!enhancedImage) return;

    setIsGeneratingVideo(true);
    setStatus('Génération de la vidéo UGC...');

    try {
      const img = new Image();
      img.onload = async () => {
        const canvas = videoCanvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        canvas.width = 1080;
        canvas.height = 1920;

        const mediaRecorder = await createVideoRecorder(canvas);
        const chunks: Blob[] = [];

        mediaRecorder.ondataavailable = (e) => {
          if (e.data.size > 0) {
            chunks.push(e.data);
          }
        };

        mediaRecorder.onstop = () => {
          const blob = new Blob(chunks, { type: 'video/webm' });
          const url = URL.createObjectURL(blob);
          setVideoUrl(url);
          setStatus('Vidéo UGC générée');
          setIsGeneratingVideo(false);
        };

        mediaRecorder.start();
        await animateVideo(ctx, img, canvas);
        
        setTimeout(() => {
          mediaRecorder.stop();
        }, 15000);
      };
      img.src = enhancedImage;
    } catch (error) {
      console.error('Video generation error:', error);
      setStatus('Erreur lors de la génération de la vidéo');
      setIsGeneratingVideo(false);
    }
  };

  const createVideoRecorder = async (canvas: HTMLCanvasElement): Promise<MediaRecorder> => {
    const stream = canvas.captureStream(30);
    return new MediaRecorder(stream, {
      mimeType: 'video/webm;codecs=vp9',
      videoBitsPerSecond: 2500000
    });
  };

  const animateVideo = async (
    ctx: CanvasRenderingContext2D,
    img: HTMLImageElement,
    canvas: HTMLCanvasElement
  ) => {
    const duration = 15000;
    const fps = 30;
    const totalFrames = (duration / 1000) * fps;
    let frame = 0;

    return new Promise<void>((resolve) => {
      const animate = () => {
        if (frame >= totalFrames) {
          resolve();
          return;
        }

        ctx.fillStyle = '#f8f9fa';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const progress = frame / totalFrames;
        const scale = 1 + Math.sin(progress * Math.PI * 2) * 0.05;
        
        const imgAspect = img.width / img.height;
        const canvasAspect = canvas.width / canvas.height;
        
        let drawWidth, drawHeight, offsetX, offsetY;
        
        if (imgAspect > canvasAspect) {
          drawHeight = canvas.height * 0.7;
          drawWidth = drawHeight * imgAspect;
        } else {
          drawWidth = canvas.width * 0.9;
          drawHeight = drawWidth / imgAspect;
        }

        offsetX = (canvas.width - drawWidth) / 2;
        offsetY = (canvas.height - drawHeight) / 2 - 100;

        ctx.save();
        ctx.translate(canvas.width / 2, offsetY + drawHeight / 2);
        ctx.scale(scale, scale);
        ctx.translate(-canvas.width / 2, -(offsetY + drawHeight / 2));
        
        ctx.shadowColor = 'rgba(0, 0, 0, 0.2)';
        ctx.shadowBlur = 20;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 10;
        
        ctx.drawImage(img, offsetX, offsetY, drawWidth, drawHeight);
        ctx.restore();

        ctx.fillStyle = '#1a1a1a';
        ctx.font = 'bold 60px Arial';
        ctx.textAlign = 'center';
        ctx.fillText('Style Authentique', canvas.width / 2, 150);

        ctx.font = '40px Arial';
        ctx.fillStyle = '#666';
        
        const texts = [
          'Découvrez ce look unique',
          'Confort et élégance',
          'Parfait pour toutes occasions',
          'Style naturel et tendance'
        ];
        
        const textIndex = Math.floor((progress * texts.length)) % texts.length;
        ctx.fillText(texts[textIndex], canvas.width / 2, canvas.height - 200);

        if (detectedItems.length > 0) {
          ctx.font = '35px Arial';
          ctx.fillStyle = '#333';
          const itemText = `${detectedItems.length} article${detectedItems.length > 1 ? 's' : ''} détecté${detectedItems.length > 1 ? 's' : ''}`;
          ctx.fillText(itemText, canvas.width / 2, canvas.height - 100);
        }

        frame++;
        requestAnimationFrame(animate);
      };

      animate();
    });
  };

  const downloadImage = () => {
    if (!enhancedImage) return;
    const link = document.createElement('a');
    link.href = enhancedImage;
    link.download = 'image-amelioree.png';
    link.click();
  };

  const downloadVideo = () => {
    if (!videoUrl) return;
    const link = document.createElement('a');
    link.href = videoUrl;
    link.download = 'video-ugc.webm';
    link.click();
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-50 via-pink-50 to-blue-50 p-4 md:p-8">
      <div className="max-w-7xl mx-auto">
        <div className="text-center mb-8">
          <h1 className="text-4xl md:text-5xl font-bold text-gray-900 mb-4">
            Générateur UGC Mode IA
          </h1>
          <p className="text-lg text-gray-600 max-w-2xl mx-auto">
            Améliorez vos images et créez des vidéos UGC professionnelles automatiquement
          </p>
        </div>

        {status && (
          <Alert className="mb-6 max-w-2xl mx-auto">
            <AlertDescription className="text-center">{status}</AlertDescription>
          </Alert>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
          <Card>
            <CardHeader>
              <CardTitle>Télécharger une image</CardTitle>
              <CardDescription>
                Glissez-déposez ou cliquez pour sélectionner une image
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div
                {...getRootProps()}
                className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition-colors ${
                  isDragActive
                    ? 'border-purple-500 bg-purple-50'
                    : 'border-gray-300 hover:border-purple-400'
                }`}
              >
                <input {...getInputProps()} />
                <Upload className="mx-auto h-12 w-12 text-gray-400 mb-4" />
                {isDragActive ? (
                  <p className="text-purple-600">Déposez l'image ici...</p>
                ) : (
                  <p className="text-gray-600">
                    Glissez une image ici ou cliquez pour sélectionner
                  </p>
                )}
              </div>

              {uploadedImage && (
                <div className="mt-6">
                  <h3 className="font-semibold mb-2">Image originale</h3>
                  <img
                    src={uploadedImage}
                    alt="Original"
                    className="w-full rounded-lg shadow-lg"
                  />
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Image améliorée</CardTitle>
              <CardDescription>
                Qualité optimisée avec IA (×2 upscale)
              </CardDescription>
            </CardHeader>
            <CardContent>
              {isProcessing ? (
                <div className="flex flex-col items-center justify-center h-64">
                  <Loader2 className="h-12 w-12 animate-spin text-purple-600 mb-4" />
                  <p className="text-gray-600">Traitement en cours...</p>
                </div>
              ) : enhancedImage ? (
                <div>
                  <img
                    src={enhancedImage}
                    alt="Enhanced"
                    className="w-full rounded-lg shadow-lg mb-4"
                  />
                  <Button onClick={downloadImage} className="w-full">
                    <Download className="mr-2 h-4 w-4" />
                    Télécharger l'image
                  </Button>
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center h-64 text-gray-400">
                  <ImageIcon className="h-12 w-12 mb-4" />
                  <p>L'image améliorée apparaîtra ici</p>
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {detectedItems.length > 0 && (
          <Card className="mb-6">
            <CardHeader>
              <CardTitle>Articles détectés</CardTitle>
              <CardDescription>
                {detectedItems.length} article{detectedItems.length > 1 ? 's' : ''} identifié{detectedItems.length > 1 ? 's' : ''} dans l'image
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                {detectedItems.map((item, index) => (
                  <div
                    key={index}
                    className="bg-purple-50 rounded-lg p-4 text-center"
                  >
                    <p className="font-semibold text-gray-900 capitalize">
                      {item.class}
                    </p>
                    <p className="text-sm text-gray-600">
                      {(item.score * 100).toFixed(1)}% confiance
                    </p>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        )}

        {enhancedImage && (
          <Card>
            <CardHeader>
              <CardTitle>Vidéo UGC</CardTitle>
              <CardDescription>
                Générez une vidéo promotionnelle de 15 secondes
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {!videoUrl && (
                  <Button
                    onClick={generateUGCVideo}
                    disabled={isGeneratingVideo}
                    className="w-full"
                    size="lg"
                  >
                    {isGeneratingVideo ? (
                      <>
                        <Loader2 className="mr-2 h-5 w-5 animate-spin" />
                        Génération en cours...
                      </>
                    ) : (
                      <>
                        <Video className="mr-2 h-5 w-5" />
                        Générer la vidéo UGC
                      </>
                    )}
                  </Button>
                )}

                {videoUrl && (
                  <div>
                    <video
                      src={videoUrl}
                      controls
                      className="w-full rounded-lg shadow-lg mb-4"
                      style={{ maxHeight: '600px' }}
                    />
                    <Button onClick={downloadVideo} className="w-full">
                      <Download className="mr-2 h-4 w-4" />
                      Télécharger la vidéo
                    </Button>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        )}

        <canvas ref={canvasRef} style={{ display: 'none' }} />
        <canvas ref={videoCanvasRef} style={{ display: 'none' }} />
      </div>
    </div>
  );
}

export default App
