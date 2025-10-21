"""
Synthetic News Headline Generator

Generates realistic news headlines across multiple categories for training
news classification models.
"""

import random
import pandas as pd
from typing import List, Tuple
import os


class NewsDataGenerator:
    """Generates synthetic news headlines for different categories."""
    
    def __init__(self):
        # Category-specific templates and keywords
        self.categories = {
            'politics': {
                'templates': [
                    "{official} announces {policy} in {location}",
                    "{official} faces criticism over {issue}",
                    "New {policy} proposal sparks {reaction}",
                    "{official} meets with {group} to discuss {topic}",
                    "Government {action} on {issue} draws {response}",
                    "{official} defends {policy} amid {criticism}",
                    "{location} {official} {action} on {issue}",
                    "{group} calls for {action} on {issue}",
                    "{official} {action} {policy} in {location}",
                    "{issue} debate continues as {official} {action}"
                ],
                'keywords': {
                    'official': ['President', 'Prime Minister', 'Senator', 'Mayor', 'Governor', 'Minister', 'Secretary'],
                    'policy': ['healthcare reform', 'tax policy', 'immigration plan', 'climate initiative', 'education bill'],
                    'location': ['Washington', 'New York', 'California', 'Texas', 'Florida', 'Congress'],
                    'issue': ['budget crisis', 'healthcare access', 'climate change', 'immigration', 'education funding'],
                    'reaction': ['controversy', 'support', 'opposition', 'debate', 'praise'],
                    'group': ['lawmakers', 'activists', 'citizens', 'business leaders', 'advocates'],
                    'topic': ['economic policy', 'social issues', 'environmental concerns', 'national security'],
                    'action': ['proposes', 'implements', 'rejects', 'supports', 'challenges'],
                    'criticism': ['backlash', 'opposition', 'controversy', 'outrage'],
                    'response': ['support', 'opposition', 'mixed reactions', 'widespread approval']
                }
            },
            'sports': {
                'templates': [
                    "{team} {action} {opponent} in {sport}",
                    "{player} {achievement} in {sport} {event}",
                    "{team} {result} {opponent} with {score}",
                    "{player} {action} {record} in {sport}",
                    "{team} {action} to {achievement} in {sport}",
                    "{sport} {event} {result} as {team} {action}",
                    "{player} {action} {team} to {result}",
                    "{team} {action} {opponent} in {sport} {event}",
                    "{player} {achievement} {record} in {sport}",
                    "{team} {action} {sport} {championship}"
                ],
                'keywords': {
                    'team': ['Lakers', 'Warriors', 'Celtics', 'Yankees', 'Dodgers', 'Cowboys', 'Patriots', 'Chiefs'],
                    'player': ['LeBron James', 'Stephen Curry', 'Tom Brady', 'Aaron Rodgers', 'Mike Trout', 'Mookie Betts'],
                    'action': ['defeats', 'beats', 'wins against', 'loses to', 'ties with', 'dominates'],
                    'opponent': ['Rockets', 'Heat', 'Bulls', 'Red Sox', 'Giants', 'Packers', 'Ravens'],
                    'sport': ['basketball', 'football', 'baseball', 'soccer', 'tennis', 'hockey'],
                    'event': ['championship', 'playoffs', 'finals', 'semifinals', 'quarterfinals'],
                    'result': ['victory', 'defeat', 'win', 'loss', 'tie'],
                    'score': ['98-95', '3-1', '2-0', '105-102', '4-2'],
                    'achievement': ['scores', 'records', 'achieves', 'wins', 'breaks'],
                    'record': ['career high', 'season best', 'franchise record', 'league record'],
                    'championship': ['title', 'championship', 'crown', 'trophy']
                }
            },
            'technology': {
                'templates': [
                    "{company} {action} {product} with {feature}",
                    "New {technology} {action} {industry}",
                    "{company} {action} {product} for {purpose}",
                    "{technology} {action} {impact} in {sector}",
                    "{company} {action} {innovation} in {field}",
                    "{product} {action} {capability} for {users}",
                    "{technology} {action} {change} in {industry}",
                    "{company} {action} {solution} for {problem}",
                    "{innovation} {action} {transformation} in {sector}",
                    "{product} {action} {advancement} in {field}"
                ],
                'keywords': {
                    'company': ['Apple', 'Google', 'Microsoft', 'Amazon', 'Tesla', 'Meta', 'Netflix', 'Uber'],
                    'action': ['launches', 'announces', 'develops', 'introduces', 'reveals', 'unveils'],
                    'product': ['iPhone', 'Android', 'Windows', 'Alexa', 'Model S', 'Oculus', 'streaming service'],
                    'feature': ['AI integration', '5G connectivity', 'advanced security', 'machine learning'],
                    'technology': ['artificial intelligence', 'blockchain', 'quantum computing', '5G', 'IoT'],
                    'industry': ['healthcare', 'finance', 'automotive', 'entertainment', 'education'],
                    'purpose': ['productivity', 'entertainment', 'communication', 'automation'],
                    'impact': ['revolutionizes', 'transforms', 'enhances', 'improves'],
                    'sector': ['healthcare', 'finance', 'retail', 'manufacturing', 'transportation'],
                    'innovation': ['breakthrough', 'advancement', 'solution', 'invention'],
                    'field': ['AI', 'robotics', 'cybersecurity', 'biotechnology', 'renewable energy'],
                    'capability': ['real-time processing', 'predictive analytics', 'automated responses'],
                    'users': ['consumers', 'businesses', 'developers', 'professionals'],
                    'change': ['disruption', 'transformation', 'evolution', 'revolution'],
                    'solution': ['platform', 'system', 'framework', 'tool'],
                    'problem': ['data management', 'security concerns', 'scalability issues'],
                    'transformation': ['digital transformation', 'automation', 'optimization'],
                    'advancement': ['breakthrough', 'milestone', 'achievement', 'progress']
                }
            },
            'entertainment': {
                'templates': [
                    "{celebrity} {action} {project} in {medium}",
                    "New {medium} {action} {audience} with {content}",
                    "{celebrity} {action} {achievement} for {work}",
                    "{medium} {action} {audience} in {genre}",
                    "{celebrity} {action} {role} in {project}",
                    "{medium} {action} {success} with {content}",
                    "{celebrity} {action} {event} in {location}",
                    "{project} {action} {audience} with {feature}",
                    "{celebrity} {action} {collaboration} with {partner}",
                    "{medium} {action} {trend} in {industry}"
                ],
                'keywords': {
                    'celebrity': ['Tom Hanks', 'Jennifer Lawrence', 'Ryan Reynolds', 'Emma Stone', 'Leonardo DiCaprio'],
                    'action': ['stars in', 'directs', 'produces', 'writes', 'performs in', 'collaborates on'],
                    'project': ['new film', 'television series', 'documentary', 'podcast', 'album'],
                    'medium': ['movie', 'TV show', 'streaming series', 'documentary', 'podcast'],
                    'audience': ['fans', 'viewers', 'listeners', 'critics', 'audiences'],
                    'content': ['drama', 'comedy', 'thriller', 'romance', 'action'],
                    'achievement': ['award', 'nomination', 'recognition', 'acclaim', 'praise'],
                    'work': ['performance', 'film', 'series', 'album', 'project'],
                    'genre': ['drama', 'comedy', 'horror', 'sci-fi', 'romance'],
                    'role': ['lead role', 'supporting role', 'cameo', 'voice role'],
                    'success': ['critical acclaim', 'commercial success', 'awards', 'popularity'],
                    'event': ['premiere', 'awards show', 'festival', 'concert', 'gala'],
                    'location': ['Hollywood', 'Broadway', 'Cannes', 'Sundance', 'Coachella'],
                    'feature': ['stunning visuals', 'compelling story', 'outstanding performances'],
                    'collaboration': ['partnership', 'duet', 'joint venture', 'team-up'],
                    'partner': ['director', 'producer', 'co-star', 'musician', 'artist'],
                    'trend': ['viral sensation', 'cultural phenomenon', 'breakthrough hit'],
                    'industry': ['film', 'television', 'music', 'streaming', 'gaming']
                }
            },
            'business': {
                'templates': [
                    "{company} {action} {result} in {market}",
                    "{company} {action} {strategy} for {growth}",
                    "{company} {action} {partnership} with {partner}",
                    "{company} {action} {investment} in {sector}",
                    "{company} {action} {expansion} in {region}",
                    "{company} {action} {innovation} for {market}",
                    "{company} {action} {acquisition} of {target}",
                    "{company} {action} {revenue} from {source}",
                    "{company} {action} {leadership} in {industry}",
                    "{company} {action} {transformation} in {sector}"
                ],
                'keywords': {
                    'company': ['Apple', 'Microsoft', 'Amazon', 'Google', 'Tesla', 'Netflix', 'Uber', 'Airbnb'],
                    'action': ['reports', 'announces', 'achieves', 'launches', 'expands', 'acquires'],
                    'result': ['record profits', 'strong growth', 'market leadership', 'revenue increase'],
                    'market': ['tech sector', 'global market', 'domestic market', 'emerging markets'],
                    'strategy': ['new initiative', 'expansion plan', 'digital transformation', 'sustainability program'],
                    'growth': ['revenue growth', 'market expansion', 'customer acquisition', 'profitability'],
                    'partnership': ['strategic alliance', 'joint venture', 'collaboration', 'merger'],
                    'partner': ['major corporation', 'startup', 'government agency', 'nonprofit'],
                    'investment': ['major funding', 'capital injection', 'R&D investment', 'infrastructure spending'],
                    'sector': ['technology', 'healthcare', 'finance', 'retail', 'manufacturing'],
                    'expansion': ['international growth', 'market penetration', 'product line extension'],
                    'region': ['Asia-Pacific', 'Europe', 'North America', 'emerging markets'],
                    'innovation': ['breakthrough technology', 'new product', 'service innovation'],
                    'acquisition': ['merger', 'takeover', 'purchase', 'integration'],
                    'target': ['competitor', 'startup', 'technology company', 'service provider'],
                    'revenue': ['record earnings', 'profit growth', 'financial success', 'strong performance'],
                    'source': ['product sales', 'subscription services', 'advertising', 'licensing'],
                    'leadership': ['market dominance', 'industry leadership', 'competitive advantage'],
                    'industry': ['technology', 'finance', 'healthcare', 'retail', 'automotive'],
                    'transformation': ['digital transformation', 'business model change', 'strategic pivot'],
                    'sector': ['technology', 'finance', 'healthcare', 'retail', 'manufacturing']
                }
            },
            'health': {
                'templates': [
                    "New {research} {action} {discovery} in {field}",
                    "{study} {action} {finding} about {condition}",
                    "{treatment} {action} {outcome} for {patients}",
                    "{research} {action} {breakthrough} in {medicine}",
                    "{study} {action} {insight} into {health_issue}",
                    "{treatment} {action} {improvement} in {condition}",
                    "{research} {action} {advancement} in {field}",
                    "{study} {action} {recommendation} for {population}",
                    "{treatment} {action} {benefit} for {patients}",
                    "{research} {action} {progress} in {medicine}"
                ],
                'keywords': {
                    'research': ['study', 'clinical trial', 'research', 'investigation', 'analysis'],
                    'action': ['reveals', 'shows', 'demonstrates', 'confirms', 'suggests'],
                    'discovery': ['breakthrough', 'finding', 'insight', 'advancement', 'progress'],
                    'field': ['medicine', 'public health', 'pharmacology', 'genetics', 'neuroscience'],
                    'study': ['research', 'clinical trial', 'investigation', 'analysis', 'survey'],
                    'finding': ['results', 'conclusions', 'evidence', 'data', 'outcomes'],
                    'condition': ['diabetes', 'cancer', 'heart disease', 'Alzheimer\'s', 'depression'],
                    'treatment': ['therapy', 'medication', 'procedure', 'intervention', 'therapy'],
                    'outcome': ['improvement', 'recovery', 'remission', 'stabilization', 'progress'],
                    'patients': ['individuals', 'people', 'patients', 'participants', 'subjects'],
                    'breakthrough': ['discovery', 'advancement', 'innovation', 'milestone', 'achievement'],
                    'medicine': ['medical field', 'healthcare', 'pharmaceuticals', 'clinical practice'],
                    'insight': ['understanding', 'knowledge', 'information', 'clarity', 'revelation'],
                    'health_issue': ['public health', 'chronic disease', 'mental health', 'preventive care'],
                    'improvement': ['better outcomes', 'enhanced treatment', 'progress', 'advancement'],
                    'advancement': ['progress', 'development', 'innovation', 'breakthrough', 'milestone'],
                    'recommendation': ['guidelines', 'advice', 'suggestions', 'protocols', 'standards'],
                    'population': ['patients', 'people', 'individuals', 'communities', 'groups'],
                    'benefit': ['advantage', 'improvement', 'positive effect', 'therapeutic value'],
                    'progress': ['advancement', 'development', 'improvement', 'breakthrough', 'milestone']
                }
            }
        }
    
    def generate_headline(self, category: str) -> str:
        """Generate a single headline for the specified category."""
        if category not in self.categories:
            raise ValueError(f"Unknown category: {category}")
        
        category_data = self.categories[category]
        template = random.choice(category_data['templates'])
        keywords = category_data['keywords']
        
        # Fill in the template with random keywords
        headline = template
        for placeholder, options in keywords.items():
            if f"{{{placeholder}}}" in headline:
                headline = headline.replace(f"{{{placeholder}}}", random.choice(options))
        
        return headline
    
    def generate_dataset(self, samples_per_category: int = 300) -> pd.DataFrame:
        """Generate a complete dataset with headlines for all categories."""
        headlines = []
        categories = []
        
        for category in self.categories.keys():
            for _ in range(samples_per_category):
                headline = self.generate_headline(category)
                headlines.append(headline)
                categories.append(category)
        
        # Create DataFrame
        df = pd.DataFrame({
            'headline': headlines,
            'category': categories
        })
        
        # Shuffle the dataset
        df = df.sample(frac=1).reset_index(drop=True)
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, filepath: str):
        """Save the dataset to CSV file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")
        print(f"Total samples: {len(df)}")
        print(f"Categories: {df['category'].value_counts().to_dict()}")


def main():
    """Generate and save the synthetic news dataset."""
    generator = NewsDataGenerator()
    
    # Generate dataset
    print("Generating synthetic news headlines...")
    df = generator.generate_dataset(samples_per_category=300)
    
    # Save dataset
    output_path = "news_category_sorter/data/synthetic_news_data.csv"
    generator.save_dataset(df, output_path)
    
    # Display sample headlines
    print("\nSample headlines:")
    for category in df['category'].unique():
        sample = df[df['category'] == category].head(2)
        print(f"\n{category.upper()}:")
        for _, row in sample.iterrows():
            print(f"  - {row['headline']}")


if __name__ == "__main__":
    main()

