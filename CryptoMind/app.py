import os
import io
import base64
from flask import Flask, render_template, jsonify
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ai_core import JoynesAI

app = Flask(__name__)
joynes = JoynesAI()


def generate_price_chart(prices, timestamps):
    try:
        plt.figure(figsize=(10, 4))
        plt.style.use('seaborn-v0_8-darkgrid')
        
        plt.plot(range(len(prices)), prices, color='#3b82f6', linewidth=2, marker='o', 
                markersize=4, markerfacecolor='#60a5fa', markeredgecolor='#3b82f6')
        
        plt.xlabel('Time', fontsize=12, fontweight='bold')
        plt.ylabel('Price (USDT)', fontsize=12, fontweight='bold')
        plt.title('BTC/USDT Price History (Last 50 Candles)', fontsize=14, fontweight='bold', pad=20)
        
        step = max(len(timestamps) // 10, 1)
        plt.xticks(range(0, len(timestamps), step), 
                  [timestamps[i] for i in range(0, len(timestamps), step)],
                  rotation=45)
        
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=100, bbox_inches='tight', facecolor='white')
        img.seek(0)
        plt.close()
        
        chart_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
        return f'data:image/png;base64,{chart_base64}'
    
    except Exception as e:
        print(f"Error generating chart: {e}")
        return None


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/api/data')
def get_data():
    try:
        analysis = joynes.get_full_analysis()
        
        if 'error' in analysis:
            return jsonify({'error': analysis['error']}), 500
        
        chart_url = None
        if analysis.get('price_history') and analysis['price_history']['prices']:
            chart_url = generate_price_chart(
                analysis['price_history']['prices'],
                analysis['price_history']['timestamps']
            )
        
        response_data = {
            'timestamp': analysis['timestamp'],
            'current_price': analysis['current_price'],
            'market_stats': analysis['market_stats'],
            'signal': analysis['signal']['signal'],
            'signal_strength': analysis['signal']['strength'],
            'ai_prediction': analysis['ai_prediction']['direction'],
            'ai_confidence': analysis['ai_prediction']['confidence'],
            'chart': chart_url,
            'indicators': {
                'rsi': round(analysis['indicators'].get('rsi', 0), 2) if analysis['indicators'] else 0,
                'macd': round(analysis['indicators'].get('macd', 0), 2) if analysis['indicators'] else 0,
                'macd_signal': round(analysis['indicators'].get('macd_signal', 0), 2) if analysis['indicators'] else 0
            }
        }
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
